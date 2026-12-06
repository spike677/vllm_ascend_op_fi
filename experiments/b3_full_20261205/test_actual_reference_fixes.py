import unittest
from unittest import mock
import torch
from fault_injection.b3.acceptance_copy_reference import mapped_reference,generic_kv_reference
from fault_injection.b3.acceptance_head_reference import head_reference
from fault_injection.b3.acceptance_reference import communication_reference
from fault_injection.b3.acceptance_semantics import record_valid
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class ActualReferenceFixTests(unittest.TestCase):
    def test_independent_kv_word_oracle_and_no_business_rng(self):
        from fault_injection.b3.generic import Recipe,transform
        rng=torch.get_rng_state().clone()
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            x=torch.arange(66,dtype=torch.float32).reshape(3,2,11).to(dtype)
            for mode in ('bitflip_sign','bitflip_exponent','nan','zero','random'):
                recipe=Recipe('kv',mode)
                got=generic_kv_reference(x,recipe,site='layer/key',call_index=7)
                expected=transform(x,recipe,site='layer/key',call_index=7)
                self.assertTrue(torch.equal(got.view(torch.uint8),expected.view(torch.uint8)),(dtype,mode))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_copy_reference_keeps_original_words_and_strict_gate(self):
        words=torch.tensor([-115,0x7fb4,0x3f80],dtype=torch.int16)
        source=words.view(torch.bfloat16);fallback=torch.zeros_like(source)
        expected=mapped_reference(source,fallback,torch.tensor(True))
        self.assertEqual(source.view(torch.int16).tolist(),words.tolist())
        self.assertNotEqual(expected.data_ptr(),source.data_ptr())
        wrong=expected.clone();wrong.view(torch.int16)[0]=0x7fff
        trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        event=trace.begin(site='k',frame=1,request_ids=['r'],eligible=True)
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(event,fallback,wrong,expected)
        self.assertEqual(trace.events[event]['counts']['applied'],0)
        self.assertTrue(torch.equal(mapped_reference(source,fallback,torch.tensor(False)),fallback))

    def test_independent_head_reverse_stages_and_rejection(self):
        x=torch.ones((1,64),dtype=torch.bfloat16);w=torch.ones((3,64),dtype=torch.bfloat16)
        result=head_reference(x,w)
        self.assertTrue(record_valid(result.semantics));self.assertEqual(result.value.shape,(1,3))
        self.assertEqual(result.semantics['elements'],96)
        wrong=dict(result.semantics,dot_max_bound_ratio=2)
        self.assertFalse(record_valid(wrong))
        with mock.patch('fault_injection.b3.acceptance_head_reference.torch.mm',return_value=torch.full((1,3),8.,dtype=torch.bfloat16)):
            with self.assertRaisesRegex(ValueError,'HEAD_DOT_FP32_ACCUMULATION'):head_reference(x,w)
        x[0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'HEAD_FINITE'):head_reference(x,w)

    def test_comm_reference_ternary_and_no_input_write(self):
        x=torch.tensor([-8.,-3.,0.,3.,8.],dtype=torch.bfloat16);before=x.clone()
        r=communication_reference(x,evidence=True)
        self.assertTrue(torch.equal(r.value,torch.tensor([-8.,0.,0.,0.,8.],dtype=x.dtype)))
        self.assertTrue(record_valid(r.semantics));self.assertTrue(torch.equal(x,before))


if __name__=='__main__':unittest.main()
