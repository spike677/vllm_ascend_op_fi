import types
import unittest
import torch
from fault_injection.b3.quant import QuantMode
from fault_injection.b3.primitives import activation_quant
from fault_injection.b3.runtime import Consumption


@torch.library.custom_op('b3_quanttest::npu_dynamic_quant',mutates_args=())
def dynamic_quant(x:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    s=x.float().abs().amax(dim=1)/127
    q=(x.float()/s.reshape(-1,1)).round().clamp(-128,127).to(torch.int8)
    return q,s


@torch.library.custom_op('b3_quanttest::npu_quant_matmul',mutates_args=())
def qmm(x1:torch.Tensor,x2:torch.Tensor,scale:torch.Tensor,pertoken_scale:torch.Tensor)->torch.Tensor:
    return ((x1.float()@x2.float())*scale.reshape(1,-1)*pertoken_scale.reshape(-1,1)).to(torch.bfloat16)


@torch.library.custom_op('b3_quanttest::gdn_core',mutates_args=('out',))
def gdn_core(b:torch.Tensor,a:torch.Tensor,out:torch.Tensor)->None:
    out.copy_(b+a)


class QuantTests(unittest.TestCase):
    def test_qmm_ba_split_copies_reach_real_mutating_consumer(self):
        for tokens in (1,8):
            x=torch.ones((tokens,64),dtype=torch.bfloat16)
            w=torch.ones((64,8),dtype=torch.int8);ws=torch.ones(8)
            r=types.SimpleNamespace(recipe={'handler':'accumulation_range'},indices={'site':0},
                counts=torch.zeros((1,3),dtype=torch.int64),pending={},request_ids=['one'],failure=None,
                weight_pointers={},kv_pointers={},kv_ledger=None,measurement=True,targets=['site'],consumer_operations=[])
            with Consumption(r):
                with QuantMode(r,'site',x):
                    q,s=dynamic_quant(x);ba=qmm(q,w,ws,s)
                b,a=ba.chunk(2,dim=-1);b=b.contiguous();a=a.contiguous()
                out=torch.empty_like(b);gdn_core(b,a,out)
            self.assertEqual(int(r.counts[0,1]),1)
            self.assertFalse(r.pending)
            self.assertIsNone(r.failure)
            self.assertEqual([x['operator'] for x in r.consumer_operations if x['numeric_consumer']],['b3_quanttest::gdn_core'])

    def test_real_pair_private_parameters_and_all_modes(self):
        x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)
        w=torch.tensor([[1,2],[3,4],[-1,2],[3,-2]],dtype=torch.int8);ws=torch.tensor([.2,.4])
        oq,os=dynamic_quant(x)
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output'):
            with self.subTest(handler=handler):
                r=types.SimpleNamespace(recipe={'handler':handler},indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),
                                        pending={},request_ids=['one','two'],failure=None)
                before=(x.clone(),w.clone(),ws.clone())
                mode=QuantMode(r,'site',x)
                with mode:
                    q,s=dynamic_quant(x)
                    actual=qmm(q,w,ws,s)
                if handler in ('saturation','requant','floor','batch'):
                    eq,es=activation_quant(x,os,handler)
                else:eq,es=oq,os
                if handler=='scale_over':es=es*64
                if handler=='scale_transfer':es=es/256
                expected=qmm(eq,w,ws,es)
                if handler=='requant_output':
                    scale=os.reshape(-1,1)/256
                    expected=(torch.round(expected.float()/scale).clamp(-128,127)*scale).to(expected.dtype)
                self.assertTrue(torch.equal(actual,expected))
                self.assertEqual(mode.calls,1)
                self.assertEqual(int(r.counts[0,0]),1)
                self.assertEqual(int(r.counts[0,1]),0 if handler=='requant_output' else 1)
                self.assertIsNone(r.failure)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip((x,w,ws),before)))

    def test_batch_one_request_skips_and_unjoined_pair_fails_without_replay(self):
        x=torch.ones((1,4));w=torch.ones((4,2),dtype=torch.int8);ws=torch.ones(2)
        r=types.SimpleNamespace(recipe={'handler':'batch'},indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),
                               pending={},request_ids=['one'],failure=None)
        mode=QuantMode(r,'site',x)
        with mode:
            q,s=dynamic_quant(x);result=qmm(q,w,ws,s)
        self.assertEqual(int(r.counts[0,0]),0)
        self.assertEqual(r.skipped_batch_frames,1)
        r.recipe={'handler':'scale_transfer'};mode=QuantMode(r,'site',x)
        with mode:result=qmm(q,w,ws,s)
        self.assertEqual(r.failure,'B3_REAL_QMM_PAIR_UNPROVEN')
        self.assertTrue(torch.isfinite(result).all())


if __name__=='__main__':unittest.main()
