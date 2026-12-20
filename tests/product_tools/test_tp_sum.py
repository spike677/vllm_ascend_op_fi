"""CPU execution of the real projection, SUM receipt and first-reader wrappers."""
import os
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

from dcatpfi_tools.service_dedicated_worker import scope
from fault_injection.b3 import service_tp_sum as prod
from fault_injection.b3.service_catalogue import CONTRACTS,TP_NAME,TP_SUM
from fault_injection.b3.service_worker import Binding
from fault_injection.b3.service_tp_operand import decide, ballot
from fault_injection.b3.service_tp_site import validate_group,SOURCES,DIST

SPEC=CONTRACTS[TP_NAME]


def local(tensor,op=dist.ReduceOp.SUM,group=None,async_op=False):
    group.sends.append(tensor.clone())
    tensor.add_(4)


class Comm:
    def __init__(self,dev):
        self.device_group=dev
        self.async_op=False
        self.duplicate=False

    def all_reduce(self,input_):
        dist.all_reduce(input_,group=self.device_group,async_op=self.async_op)
        if self.duplicate:
            dist.all_reduce(input_,group=self.device_group)
        return input_


class Linear:
    input_size_per_partition,output_size=4,8
    input_is_parallel=reduce_results=True
    custom_op=bias=None
    quant_method='unquantized'

    def __init__(self,comm):
        self.comm=comm

    def forward(self,x):
        return self.comm.all_reduce(x)


class Project:
    def forward(self,x):
        return self.linear.forward(x)

    def _forward_o_proj(self,x):
        return self.linear.forward(x).clone()


class Reader:
    def combine_and_mix(self,prev_block_output):
        return prev_block_output+2

    def hc_post(self,x):
        return x+2


class Runner:
    def prepare_inputs(self,*a): pass
    def _prepare_inputs(self,*a): pass
    def execute_model(self,*a): pass


class SumScope(unittest.TestCase):
    def test_legacy_permissions_are_distinct(self):
        with patch.dict(os.environ,{'DCAT_DEDICATED_DP':'isolated-q4-2x1','DCAT_DEDICATED_TASK':'tp-sum'}):
            with self.assertRaisesRegex((ValueError,RuntimeError),'TP_SUM_REQUIRES_TP2'):
                scope()
        with patch.dict(os.environ,{'DCAT_DEDICATED_DP':'isolated-q4-1x2','DCAT_DEDICATED_TASK':'tp-sum'}):
            self.assertEqual(scope(),(TP_NAME,))
        with self.assertRaises(ValueError):
            replace(SPEC,gain=7)

    def test_member_order_and_physical_slice(self):
        plan=dict(model='q4',group=[5,2],group_name='tp:0',op='SUM',dtype='bf16',bits=8,
                  step='local_absmax',unsharded_tokens=True,consumer=TP_SUM.reader('q4'),
                  sources=dict(SOURCES['q4'],dist=DIST))
        sites=[dict(site='layer.self_attn.o_proj',method='Q4Sum',role=TP_SUM.key,dispatch=plan,
                    operands=dict(input_width=4,output_width=8),
                    ownership=dict(rank=r,input_columns=[i*4,(i+1)*4],output_width=8))
               for i,r in enumerate([5,2])]
        validate_group(sites,[5,2],SPEC)
        for ranks in ([2,5],[5],[5,5]):
            with self.assertRaises(ValueError):
                validate_group(sites,ranks,SPEC)
        sites[1]['ownership']['input_columns']=[0,4]
        with self.assertRaises(ValueError):
            validate_group(sites,[5,2],SPEC)

    def test_padding(self):
        x=dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['A'],token_row_ranges={'A':[1,3]})
        with self.assertRaisesRegex(ValueError,'TP_PADDED'):
            prod.active_map((x,{'A':2}),3)


@unittest.skipUnless(hasattr(sys,'monitoring'),'CPython monitoring')
class SumRun(unittest.TestCase):
    def run_step(self,q4=True,mode='ok'):
        runner,reader,project,dev=Runner(),Reader(),Project(),NS(sends=[])
        comm=Comm(dev)
        group=NS(ranks=[3,6],cpu_group=object(),device_group=dev,rank_in_group=0,
                 unique_name='tp:1',device_communicator=comm)
        linear=project.linear=Linear(comm)
        self.assertNotIn('forward',vars(linear))
        models=NS(get_tp_group=lambda:group)
        stamp=dict(service='s',owner='o',generation=2,action='enable')
        comm.async_op=mode=='async'
        def vote(src,tp,key,step,rows,width,eligible,**options):
            return decide(src,tp,key,step,rows,width,eligible,**options,exchange=lambda g,r:
                          [r,ballot(g.ranks,6,key,step,src.shape,mode!='peer')])
        with ExitStack() as ctx:
            ctx.enter_context(patch.dict(sys.modules,{'vllm.distributed.parallel_state':models}))
            ctx.enter_context(patch.object(dist,'all_reduce',local))
            ctx.enter_context(patch.object(prod,'decide',vote))
            ctx.enter_context(patch.object(prod,'local_objects',return_value=('target',reader,project,linear,reader)))
            binding=Binding(runner,linear,prod.Q4Sum if q4 else prod.V41Sum,None,role=TP_SUM)
            binding.site='target'
            binding.step('drained',stamp,TP_NAME)
            binding.step('applied',stamp,TP_NAME)
            obj=binding.live
            slot=obj.watch.slot
            self.addCleanup(self.check_idle,slot)
            try:
                other=torch.ones(1,8,dtype=torch.bfloat16)
                comm.all_reduce(other)
                self.assertEqual(obj.report()['sums'],0)
                self.assertTrue(torch.all(other==5))
                comm.duplicate=mode=='duplicate'
                for step in (1,2):
                    x=torch.arange(24,dtype=torch.bfloat16).view(3,8)
                    original=x.clone()
                    def forward(scheduler):
                        obj.steps+=1
                        obj.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',
                                        request_ids=['X','Y'],token_row_ranges={'X':[0,1],'Y':[1,3]}),
                                   {'X':1,'Y':2})
                        out=project.forward(x) if q4 else project._forward_o_proj(x)
                        if mode=='missing':
                            return out
                        if mode=='wrong':
                            out=out.clone()
                        return reader.combine_and_mix(out) if q4 else reader.hc_post(out)
                    result=obj.execute(forward,None)
                    if mode=='ok':
                        self.assertTrue(torch.equal(x,original))
                        self.assertFalse(torch.equal(original,dev.sends[-1]))
                        self.assertTrue(torch.equal(result,(dev.sends[-1]+4)+2))
                    else:
                        break
                report=binding.snapshot()
                self.assertEqual(len(dev.sends),1+step+int(comm.duplicate))
                if mode=='ok':
                    self.assertEqual(report['readers'],2)
                    self.assertEqual(report['unchanged_sources'],2)
                    self.assertEqual(report['attempts']['hits'],2)
                    self.assertIsNone(report['first_failure'])
                    self.assertFalse(report['native_proven'])
                    if q4:
                        for row in report['receipts']:
                            self.assertEqual(row['source_sample']['valid'],row['rows'])
                            self.assertEqual(row['source_sample']['padding_changed'],0)
                else:
                    self.assertEqual(report['attempts']['failed'],1)
                    self.assertEqual(report['attempts']['hits'],0)
                    self.assertIsNotNone(report['first_failure'])
                    if mode=='peer':
                        self.assertTrue(torch.equal(original,dev.sends[-1]))
                        self.assertEqual(report['refusals'],1)
            finally:
                stamp.update(action='disable')
                binding.step('drained',stamp,TP_NAME)
                self.assertTrue(binding.step('applied',stamp,TP_NAME)['idle_audit'])
                self.assertTrue(obj.report()['idle'])
                self.assertNotIn('forward',vars(linear))
                self.assertNotIn('all_reduce',vars(comm))

    def check_idle(self,slot):
        self.assertIsNone(sys.monitoring.get_tool(slot))

    def test_in_place_reader(self):
        self.run_step()

    def test_copy_out_reader(self):
        self.run_step(False)

    def test_fail_closed(self):
        for mode in ('wrong','missing','peer','async','duplicate'):
            with self.subTest(mode=mode):
                self.run_step(mode=mode)
