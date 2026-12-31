"""CPU reader/restore checks for two independent DP replicas of four TP ranks."""
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from fault_injection.b3 import service_matmul_v41 as gemm, service_tp_sum as sums
from fault_injection.b3.service_catalogue import CONTRACTS, TP_NAME
from fault_injection.b3.service_destination import V41Destination
from fault_injection.b3.service_destination_read import ResidualRead
from fault_injection.b3.service_matmul_ops import cancellation
from fault_injection.b3.service_matmul_private import private_inputs
from fault_injection.b3.service_matmul_result import verify_pair
from fault_injection.b3.service_tp_operand import ballot, decide, prepare
from fault_injection.engines.collective_quant_error import quantize_dequantize
from test_service_matmul_linear import unquantized_stub
from test_tp_sum import Comm, Linear, Reader, Project


def batches():
    for physical in range(4,17):
        for n in range(1, min(5, physical)+1):
            for dp in range(2):
                # Different active suffix lengths on each replica of the same step.
                valid = n if dp == 0 else 1 + n % min(5, physical)
                for tp in range(4):
                    yield 4*dp+tp, valid, physical


def fixture(rank, n, physical):
    sizes = [1, n-1] if n > 1 else [1]
    ids = [f'{rank//4}-{i}' for i in range(len(sizes))]
    offsets = np.cumsum([0]+sizes)
    idx = np.repeat(np.arange(len(sizes)), sizes)
    counts = np.array(sizes)
    sched = NS(num_scheduled_tokens=dict(zip(ids, sizes)), total_num_scheduled_tokens=n,
               scheduled_spec_decode_tokens={})
    runner = NS(use_dcp=False, dcp_size=1,
                vllm_config=NS(parallel_config=NS(prefill_context_parallel_size=1),
                               speculative_config=None),
                input_batch=NS(req_ids=ids, num_reqs=len(ids),
                               req_id_to_index={k:i for i,k in enumerate(ids)}),
                num_scheduled_tokens=NS(np=counts), query_start_loc=NS(np=offsets),
                req_indices=NS(np=idx), _prepare_inputs=lambda s,c:(None,None,n))
    def execute(scheduler_output):
        runner._prepare_inputs(scheduler_output, counts)
        return runner.step()
    runner.execute_model = execute
    swa = NS(num_actual_tokens=n, num_reqs=len(ids), query_start_loc=torch.tensor(offsets),
             seq_lens=torch.tensor(sizes), positions=torch.cat([torch.arange(i) for i in sizes]))
    residual = torch.full((physical,2,4), rank+1., dtype=torch.bfloat16)
    return runner, sched, NS(swa=swa), residual


def same_bits(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


def reduce_four(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    group.sends.append(tensor.clone())
    parts = list(group.references)
    parts[group.index] = tensor
    tensor.copy_(torch.stack(parts).sum(0))


def vote(x, group, key, step, rows, width, eligible, **options):
    def exchange(g, record):
        return [record if i==g.rank_in_group else ballot(g.ranks, r, key, step, x.shape, True)
                for i,r in enumerate(g.ranks)]
    return decide(x, group, key, step, rows, width, eligible, exchange=exchange, **options)


class PaddedDomains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = torch.library.Library('dcat_padded', 'FRAGMENT')
        cls.lib.define('hc(Tensor x, Tensor residual) -> Tensor')
        cls.lib.impl('hc', lambda x,r: r+x.unsqueeze(-2), 'CPU')
        cls.lib.define('join(Tensor x, str group_name) -> Tensor')
        # The four members have the same exact full-K operand construction.
        cls.lib.impl('join', lambda x,group_name: torch.stack([x]*4).sum(0), 'CPU')

    def cycle(self, obj, runner, sched, n, physical, saved):
        obj.attach()
        pins = list(obj.pins)
        try:
            value = runner.execute_model(sched)
            self.assertIsNone(obj.first_failure)
            self.assertIsNone(obj.pending)
            self.assertEqual(obj.stats.counts['hits'], 1, (n,physical,obj.stats.history))
            self.assertEqual(obj.stats.counts['consumed'], 1)
            self.assertEqual(obj.padding, physical-n)
        finally:
            obj.detach()
        self.assertFalse(obj.pins)
        for target,key,_,base,owned in pins:
            self.assertEqual(getattr(target,key), base)
            self.assertEqual(key in vars(target), owned)
        for x,ptr,copy in saved:
            self.assertEqual(x.data_ptr(), ptr)
            self.assertTrue(same_bits(x, copy))
        return value

    @staticmethod
    def saved(*tensors):
        return [(x,x.data_ptr(),x.clone()) for x in tensors]

    @torch.inference_mode()
    def test_destination(self):
        for rank,n,m in batches():
            runner,sched,meta,r = fixture(rank,n,m)
            p = torch.ones((m,4), dtype=r.dtype)
            source = torch.arange(m*4, dtype=r.dtype).view(m,2,2)
            source[n:] = float('nan')
            # Half of the members see a sliced return, half see full backing.
            raw = source if rank%2 else source[:n]
            obj = V41Destination.__new__(V41Destination)
            obj._init_schedule(runner, object(), None, NS(gain=1,mode="attention_residual"), True)
            obj.q4, obj.width, obj.channels, obj.heads, obj.dim = False,4,2,2,2
            obj.path, obj.bound = ResidualRead(obj), lambda: True
            obj.post_op = torch.ops.dcat_padded.hc.default
            obj.impl = NS(role=NS(has_long_context=False), _forward_attention=lambda *a:raw)
            def post(x,residual):
                return obj.post_op(x.unsqueeze(0),residual.unsqueeze(0)).squeeze(0)
            obj.layer = NS(hc_pre=lambda x:x, hc_post=post)
            def step():
                obj.layer.hc_pre(r)
                obj.impl._forward_attention(obj.module,raw,meta,None)
                return obj.layer.hc_post(p,r)
            runner.step = step
            baseline = runner.execute_model(sched)
            out = self.cycle(obj,runner,sched,n,m,self.saved(r,p,source))
            self.assertTrue(same_bits(out[:n,0],raw[:n].flatten(1)+p[:n]))
            self.assertTrue(same_bits(out[n:],baseline[n:]))
            self.assertTrue(same_bits(out[:,1],baseline[:,1]))
            self.assertTrue(same_bits(runner.execute_model(sched),baseline))

    @torch.inference_mode()
    def test_tp_sum(self):
        for rank,n,m in batches():
            runner,sched,_,_ = fixture(rank,n,m)
            base = (rank//4)*4
            parts = [(torch.arange(m*8,dtype=torch.bfloat16).view(m,8)+i)
                     for i in range(base,base+4)]
            for value in parts:
                value[0,0] = 0.03125  # Must round to zero for every chosen physical extent.
            refs = [quantize_dequantize(t)[0] for t in parts]
            dev = NS(index=rank%4,references=refs,sends=[])
            comm = Comm(dev)
            group = NS(ranks=list(range(base,base+4)),rank_in_group=dev.index,
                       cpu_group=object(),device_group=dev,unique_name=f'tp:{rank//4}',
                       device_communicator=comm)
            project,reader = Project(),Reader()
            linear = project.linear = Linear(comm)
            x = parts[dev.index]
            runner.step = lambda: reader.hc_post(project._forward_o_proj(x))
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, {
                    'vllm.distributed.parallel_state':NS(get_tp_group=lambda:group)}))
                stack.enter_context(patch.object(dist,'all_reduce',reduce_four))
                stack.enter_context(patch.object(sums,'decide',vote))
                objects = ('target',reader,project,linear,reader)
                stack.enter_context(patch.object(sums,'local_objects',return_value=objects))
                obj = sums.V41Sum(runner,linear,None,CONTRACTS[TP_NAME],site='target')
                obj.operation = 'tp-test'
                out = self.cycle(obj,runner,sched,n,m,self.saved(*parts))
                self.assertTrue(obj.report()['idle'])
                self.assertEqual(len(dev.sends),1)
                self.assertTrue(same_bits(dev.sends[0],refs[dev.index]))
                self.assertTrue(same_bits(out,torch.stack(refs).sum(0)+2))
                row, = obj.receipts
                sample = row['source_sample']
                self.assertEqual((sample['valid'],sample['padding']),(n,m-n))
                self.assertEqual(row['reader'],row['published'])
                self.assertEqual(sample['valid_changed']+sample['padding_changed'],row['changed'])
                self.assertGreater(sample['valid_changed'],0)
                # The synthetic backend, like an in-place SUM, owns its argument.
                dev.references = parts
                runner.step = lambda: reader.hc_post(project._forward_o_proj(x.clone()))
                self.assertTrue(same_bits(runner.execute_model(sched),torch.stack(parts).sum(0)+2))

    @torch.inference_mode()
    def test_full_k(self):
        op = unquantized_stub()
        def call(*a, **kw):
            return gemm_call(*a, **kw, fmt=lambda t:2, free=lambda:4<<30)
        gemm_call = gemm.OperandCall
        with patch.object(gemm,'OperandCall',call):
            for rank,n,m in batches():
                runner,sched,meta,r = fixture(rank,n,m)
                obj = gemm.V41Range.__new__(gemm.V41Range)
                w = torch.full((4,32),1.+rank,dtype=r.dtype)
                x = torch.full((m,32),2.,dtype=r.dtype)
                p = torch.empty((m,4),dtype=r.dtype)
                obj._init_schedule(runner,NS(weight=w),None,NS(gain=1),True)
                obj.attn, obj.bound = object(), lambda:True
                obj.totals, obj.group_name = Counter(), f'tp:{rank//4}'
                obj.weight, obj.linear = w, op
                obj.reduce = torch.ops.dcat_padded.join.default
                obj.hc = torch.ops.dcat_padded.hc.default
                obj.method = NS(apply=lambda layer,a,bias=None: op(a,layer.weight,bias))
                def project(attn,output,hidden,metadata,*,projected):
                    local = obj.method.apply(obj.module,x)
                    projected.copy_(obj.reduce(local,obj.group_name))
                    return projected
                obj.impl = NS(_project_output=project)
                def post(x,residual,post,comb):
                    return obj.hc(x.unsqueeze(0),residual.unsqueeze(0)).squeeze(0)
                obj.layer = NS(hc_post=post)
                def step():
                    output = x[:n] if rank%2 else x
                    value = obj.impl._project_output(obj.attn,output,x,meta,projected=p)
                    return obj.layer.hc_post(value,r,None,None)
                runner.step = step
                baseline = runner.execute_model(sched)
                result = self.cycle(obj,runner,sched,n,m,self.saved(x,w,r))
                facts = next(iter(obj.examples.values()))['read']
                self.assertTrue(facts['operands_verified'] and facts['bits_verified'])
                self.assertEqual((facts['valid_rows'],facts['physical_rows']),(n,m))
                self.assertEqual(obj.totals['received_rows'],n)
                self.assertEqual(obj.totals['joined'],1)
                self.assertTrue(torch.isfinite(p[n:]).all() and not p[n:].count_nonzero())
                self.assertTrue(same_bits(result[n:],r[n:]))
                self.assertTrue(same_bits(runner.execute_model(sched),baseline))

    def test_zero_padding_and_discontiguous_rows(self):
        plan = cancellation(32,pattern='half')
        for grouped in (True,False):
            x = torch.randn((5,2,32) if grouped else (5,32),dtype=torch.bfloat16)
            w = torch.randn((2,32,4) if grouped else (4,32),dtype=x.dtype)
            kw = dict(grouped=grouped,live_rows=(1,3,4))
            a,b = private_inputs(x,w,plan,storage_format=lambda _:2,available_bytes=10000,**kw)
            self.assertTrue(verify_pair(a,b,plan,**kw)['operands_verified'])
            self.assertFalse(a[[0,2]].view(torch.int16).count_nonzero())
            self.assertTrue(torch.all(a[[1,3,4]]==float(2**plan.exponent)))
            a[2].fill_(-0.)
            with self.assertRaisesRegex(ValueError,'PADDING_DRIFT'):
                verify_pair(a,b,plan,**kw)

    def test_tiled_send_matches_whole_buffer(self):
        from fault_injection.b3 import service_tp_operand as operands
        for zero in (True,False):
            x = torch.arange(144,dtype=torch.bfloat16).reshape(16,9)
            if zero:
                x.zero_()
            x[11,2] = float('inf')
            x[15,3] = float('nan')
            before = x.clone()
            expected = prepare(x,len(x),9,valid_rows=5)
            with patch.object(operands,'_TILE',17):
                actual = prepare(x,len(x),9,valid_rows=5)
                actual.verify_source(x)
            self.assertTrue(same_bits(x,before) and same_bits(actual.tensor,expected.tensor))
            self.assertEqual(actual.source_sample,expected.source_sample)
            self.assertEqual(actual.step_fp32,expected.step_fp32)
            self.assertEqual(actual.changed,expected.changed)
            self.assertEqual(len(actual.source_sample['words']),64)

    def test_only_valid_changes_count(self):
        x = torch.tensor([[0.,0.],[1.,0.011],[float('nan'),float('inf')]],dtype=torch.bfloat16)
        before = x.clone()
        prepared = prepare(x,3,2,valid_rows=1)
        self.assertTrue(same_bits(before,x))
        self.assertTrue(torch.isfinite(prepared.tensor).all())
        self.assertEqual(prepared.source_sample['padding_sanitized'],2)
        obj = NS(watch=NS(probe=None),padding=0)
        self.assertEqual(sums.TPSum.committed_reader(obj,dict(source_sample=prepared.source_sample)),0)
        self.assertGreater(prepared.source_sample['padding_changed'],0)
        self.assertEqual(obj.padding,2)
        x[0,0] = float('nan')
        with self.assertRaisesRegex(ValueError,'NONFINITE'):
            prepare(x,3,2,valid_rows=1)
