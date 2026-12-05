import types
import unittest
import torch
from fault_injection.b3.matmul import reverse_head_row,limited_qmm_row,HeadMode
from fault_injection.b3.runtime import Runtime,Consumption
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3.attention import AttentionMode


@torch.library.custom_op('b3_reductiontest::npu_fused_infer_attention_score',mutates_args=())
def fia(query:torch.Tensor,input_layout:str,actual_seq_lengths:list[int],actual_seq_lengths_kv:list[int],sparse_mode:int,block_table:torch.Tensor|None=None)->tuple[torch.Tensor,torch.Tensor]:
    return query.clone(),torch.zeros(1)


class ReductionTests(unittest.TestCase):
    def make(self):
        return types.SimpleNamespace(indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),
            pending={},failure=None,weight_pointers={},kv_pointers={})

    def test_reverse_complete_k_once_bias_once_other_rows_unchanged(self):
        x=torch.ones((3,65),dtype=torch.bfloat16);w=torch.ones((5,65),dtype=torch.bfloat16)
        bias=torch.arange(5,dtype=torch.bfloat16)
        # 32 reverse partitions cover 65 elements once. Coarse truncation of
        # the cumulative powers saturates here at four, then bias is added once.
        result=reverse_head_row(x,w,bias)
        self.assertTrue(torch.equal(result,torch.full((1,5),4,dtype=torch.bfloat16)+bias))
        module=types.SimpleNamespace(weight=w);r=self.make();original=torch.nn.functional.linear(x,w,bias)
        with Consumption(r),HeadMode(r,'s',module):
            changed=torch.nn.functional.linear(x,w,bias)
            consumed=changed+1
        self.assertTrue(torch.equal(changed[:-1],original[:-1]))
        self.assertTrue(torch.equal(changed[-1:],result))
        self.assertFalse(r.pending)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])

    def test_qmm_range_matches_integer_reference_all_columns_bias_once(self):
        q=torch.arange(-128,128,dtype=torch.int16).to(torch.int8).reshape(2,128)
        w=torch.arange(128*7,dtype=torch.int16).reshape(128,7).to(torch.int8)
        ps=torch.tensor([.1,.2]);scale=torch.arange(1,8).float()/10;bias=scale+3
        expected=(q[-1:,:2].long()@w[:2].long()).double()*float(ps[-1])*scale.double()+bias.double()
        actual=limited_qmm_row(q,w,scale,ps,bias)
        self.assertTrue(torch.allclose(actual.double(),expected,rtol=1e-6,atol=1e-6))

    def test_prefill_last_row_and_copy_to_real_numeric_consumer(self):
        q=torch.ones((4,2,3));r=self.make()
        r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        r.targets=['s'];r.sequence=1;r.request_ids=['r'];r.trace_pending={}
        r._trace_replacement=types.MethodType(Runtime._trace_replacement,r)
        r._trace_consumed=types.MethodType(Runtime._trace_consumed,r)
        with Consumption(r),AttentionMode(r,'s'):
            result,_=fia(q,'TND',[4],[4],3)
            copied=torch.empty_like(result);copied.copy_(result)
            final=copied*2
        self.assertTrue(torch.equal(final[:-1],q[:-1]*2))
        self.assertTrue(torch.equal(final[-1],q[-1]/32))
        self.assertFalse(r.pending);self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[0]['readers'],['aten::mul'])
        with AttentionMode(r,'s'):fia(q[:1],'TND',[1],[1],3)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
