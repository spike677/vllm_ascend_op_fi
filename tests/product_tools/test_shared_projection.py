"""Training-free, native-free checks of the shared expert consumer contract."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import sys

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_shared_projection import A8, Pair, ReadChain
from fault_injection.b3.service_shared_reference import physical_index, SharedReference


def layer(x,y):
    return NS(weight=torch.zeros(x,y,dtype=torch.int8),weight_scale=torch.ones(y,dtype=torch.bfloat16),
              weight_scale_fp32=torch.ones(y),output_partition_sizes=[y//2]*2,input_size_per_partition=x)


def owner(mode='TENSOR_PARALLEL'):
    return NS(layer=NS(gate_up_proj=layer(4,6),down_proj=layer(3,4)),
              moe_config=NS(tp_group=NS(ranks=[6,2],rank_in_group=1,world_size=2),is_sequence_parallel=False),
              parallel_mode=lambda:NS(name=mode),situ_activation=None,
              _select_mlp_path=lambda:NS(name=A8))


def bind(mode='TENSOR_PARALLEL'):
    return Pair.bind(4,owner(mode),2,[6,2])


def begin(count=3,split=False):
    pair=bind('SHARED_EXPERT_DATA_PARALLEL_ONLY') if split else bind()
    spans=(Span('one',0,count),)
    c=ReadChain(7,pair,spans,count,(count,count%2) if split else None)
    x=torch.ones(c.rows,4,dtype=torch.bfloat16)
    c.prepared(x,[x.to(torch.int8),torch.ones(c.rows)],9)
    return c


def multiply(c,stream=9,replace=None):
    gate=c.phase=='gate'
    obj=c.physical.gate if gate else c.physical.down
    dtype=torch.int32 if gate else torch.bfloat16
    s=None if gate else c.s
    out=torch.ones(c.rows,obj.weight.shape[1],dtype=dtype)
    c.matmul((c.q,obj.weight,obj.weight_scale),dict(pertoken_scale=s if replace is None else replace,
                                                      output_dtype=dtype,bias=None),out,stream)
    return out


def activate(c,**kw):
    gate=c.physical.gate
    args=dict(x=c.submitted,weight_scale=gate.weight_scale_fp32,activation_scale=c.s,
              activate_left=True,quant_mode=1,swiglu_mode=1)
    c.activation((),{**args,**kw},(torch.ones(c.rows,3,dtype=torch.int8),torch.ones(c.rows)),9)


def complete(c,damaged=False):
    multiply(c)
    activate(c)
    y=multiply(c)
    if c.metadata:
        y=torch.ones(c.total,4,dtype=y.dtype)
        if damaged:
            y[-1,0]=0
    c.output(y)
    return y


class SharedTest(TestCase):
    def test_live_operands(self):
        c=begin()
        y=complete(c)
        other=y*3
        c.reduced(y,other)
        info=c.joined(([other],[y]),[other+y])
        self.assertEqual((info['logical'],info['physical'],info['valid'],info['injections']),(7,4,3,0))
        self.assertTrue(info['consumed'])

    def test_padding_not_an_event(self):
        for n,valid in ((3,1),(4,2),(1,0)):
            c=begin(n,True)
            y=complete(c)
            c.reduced(y,y)
            info=c.joined(([y],[y]),[y+y])
            self.assertEqual((info['valid'],info['consumed']),(valid,bool(valid)))
        with self.assertRaisesRegex(ValueError,'GATHER_VALUE'):
            complete(begin(3,True),True)

    def test_bad_layout_and_members(self):
        ctl=owner()
        with self.assertRaisesRegex(ValueError,'TP_GROUP'):
            Pair.bind(0,ctl,2,[2,6])
        ctl.layer.down_proj.weight_scale=torch.ones(4,dtype=torch.int64)
        with self.assertRaisesRegex(ValueError,'ENCODING'):
            Pair.bind(0,ctl,2,[6,2])
        with self.assertRaisesRegex(ValueError,'SPLIT'):
            ReadChain(0,bind('SHARED_EXPERT_DATA_PARALLEL_ONLY'),[Span('x',0,3)],3,(3,0))

    def test_unproven_pair(self):
        c=begin()
        with self.assertRaisesRegex(ValueError,'ORDER'):
            multiply(c,10)
        multiply(c)
        for key,t in (('weight_scale',c.physical.gate.weight_scale_fp32),
                      ('x',c.submitted),('activation_scale',c.s)):
            with self.assertRaisesRegex(ValueError,'ACTIVATION_OPERANDS'):
                activate(c,**{key:t.clone()})
        activate(c)
        with self.assertRaisesRegex(ValueError,'DOWN_PAIR'):
            multiply(c,replace=c.s.clone())

    def test_join_uses_unchanged_first_operand(self):
        c=begin()
        y=complete(c)
        with self.assertRaisesRegex(ValueError,'REDUCTION'):
            c.reduced(y.clone(),y)
        c.reduced(y,y)
        with self.assertRaisesRegex(ValueError,'JOIN_INPUT'):
            c.joined(([y.clone()],[y]),[y])
        y[0,0]=0
        with self.assertRaisesRegex(ValueError,'JOIN_CHANGE'):
            c.joined(([y],[y]),[y])

    def test_nested_physical_owner_requires_the_actual_cursor(self):
        exp=object()
        ctx=NS(moe_layer_index=1,all_moe_layers=['a'],no_compile_layers={'a':exp})
        with patch.dict(sys.modules,{'vllm.forward_context':NS(get_forward_context=lambda:ctx)}):
            args=(3,0,dict(start=3),NS(rows=[0]),exp)
            self.assertEqual(physical_index(*args),'replay_cursor')
            ctx.no_compile_layers['a']=object()
            with self.assertRaisesRegex(ValueError,'CURSOR'):
                physical_index(*args)
            with self.assertRaisesRegex(ValueError,'REPLAY_ID'):
                physical_index(2,*args[1:])

    def test_reference_cannot_start_a_transition(self):
        import asyncio
        import os
        from dcatpfi_tools.service_dedicated import PairedControl
        from dcatpfi_tools.service_dedicated_worker import DedicatedWorker
        c=NS(rehearsal=False,producers=True,grouped=False,v41=True)
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-v41-1x2',
                        DCAT_DEDICATED_TASK='v41-shared-reference'):
            for action in ('enable','disable'):
                self.assertEqual(asyncio.run(PairedControl.command(c,action,{})),
                                 dict(exit_code=4,code='REFERENCE_ONLY',state_unchanged=True))
            for stage in ('drained','applied'):
                with self.assertRaisesRegex(ValueError,'REFERENCE_ONLY'):
                    DedicatedWorker.dcat_visual_step(None,stage,{})

    def test_failed_observation_keeps_result_and_reports_no_coverage(self):
        import json
        import tempfile
        from pathlib import Path
        class Runner:
            decoder_replay=None

            def execute_model(self, step):
                return 'original'

        inv=NS(runner=Runner(),replay_plan=None,identity=dict(rank=6,boot='generation'))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            obs=SharedReference(inv,root)
            obs.attach()
            step=NS(total_num_scheduled_tokens=7)
            self.assertEqual(inv.runner.execute_model(step),'original')
            (root/'observe-next').touch()
            self.assertEqual(inv.runner.execute_model(step),'original')
            self.assertNotIn('execute_model',vars(inv.runner))
            out=json.loads((root/'shared-read-6').read_bytes())
            self.assertFalse(out['complete'])
            self.assertEqual(out['pins'],0)
            self.assertEqual(out['failure']['phase'],'stage')
