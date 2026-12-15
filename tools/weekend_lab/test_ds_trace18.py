"""A selector and an operator can consume the module parameters without module.forward."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest
import torch
from ds_trace18 import Trace


class Selector:
    def _select_experts(self,*,router_logits):
        return router_logits.topk(2)


class OperatorTrace(unittest.TestCase):
    def setUp(self):
        self.gate=NS(tid2eid=None)
        self.expert=Selector()
        self.mlp=NS(gate=self.gate,hash=False,experts=NS(routed_experts=self.expert))
        self.w=torch.ones((4,8),dtype=torch.int8)
        self.s=torch.ones(8)
        self.shared=NS(weight=self.w,weight_scale=self.s)
        self.parent='model.layers.9.mlp'
        self.target=self.parent+'.shared_experts.down_proj'
        model={self.parent:self.mlp,self.parent+'.gate':self.gate,self.target:self.shared}
        self.runner=NS(model=NS(get_submodule=model.__getitem__),
                       vllm_config=NS(model_config=NS(hf_text_config=NS(n_routed_experts=4,num_experts_per_tok=2))))

    def test_routing_real_selection_and_restore(self):
        fn=self.expert._select_experts
        tr=Trace(self.runner,self.parent+'.gate',13,'s')
        x=torch.arange(12,dtype=torch.float32).reshape(3,4)
        self.expert._select_experts(router_logits=x[:,:3])
        self.assertEqual(tr.seen,0)
        got=self.expert._select_experts(router_logits=x)
        self.assertTrue(torch.equal(got.indices,fn(router_logits=x).indices))
        self.assertEqual(tr.remove('s')['example']['scores']['shape'],[3,4])
        self.assertNotIn('_select_experts',vars(self.expert))
        self.assertIs(self.expert._select_experts.__func__,fn.__func__)
        self.assertIs(self.expert._select_experts.__self__,fn.__self__)

    def test_hash_route_not_observed_as_nonhash(self):
        self.mlp.hash=True
        with self.assertRaisesRegex(ValueError,'NONHASH_ROUTER'):
            Trace(self.runner,self.parent+'.gate',13,'s')
        self.assertNotIn('_select_experts',vars(self.expert))

    def test_qmm_requires_shared_weight_scale_and_expected_output(self):
        y=torch.ones((64,8),dtype=torch.bfloat16)
        calls=[]
        def product(x1,x2,scale):
            calls.append(1)
            return y[:x1]
        m=NS(npu_quant_matmul=product)
        with patch.dict(sys.modules,{'torch_npu':m}):
            tr=Trace(self.runner,self.target,23,'s')
            m.npu_quant_matmul(64,self.w.clone(),self.s)
            m.npu_quant_matmul(64,self.w,self.s.clone())
            m.npu_quant_matmul(63,self.w,self.s)
            self.assertEqual(tr.seen,0)
            out=m.npu_quant_matmul(64,self.w.view_as(self.w),scale=self.s)
            self.assertEqual(out.data_ptr(),y.data_ptr())
            self.assertEqual(len(calls),4)
            self.assertEqual(tr.seen,1)
            with self.assertRaisesRegex(ValueError,'TRACE_OWNER'):tr.remove('other')
            end=tr.remove('s')
            self.assertTrue(end['removed'])
            self.assertEqual(end['writes'],0)
            self.assertEqual(end['example']['operator'],'npu_quant_matmul')
            self.assertIs(m.npu_quant_matmul,product)
