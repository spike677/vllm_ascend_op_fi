import copy
import unittest
import torch
from fault_injection.b3 import pre_rope_fragment as f
from fault_injection.b3.primitives import key_quant


class PreRopeFragmentTests(unittest.TestCase):
    def test_inference_tensor_still_requires_exact_input_bytes(self):
        with torch.inference_mode():
            value=torch.ones(2,dtype=torch.bfloat16);first=f.tensor_fact(value)
            self.assertIsNone(first['version']);value.add_(1)
            self.assertFalse(f.same_region(first,f.tensor_fact(value)))

    def fixture(self):
        schema=torch._C.parse_schema('test::rotary(Tensor qkv, Tensor cos_sin, int heads, float eps) -> Tensor')
        actual=dict(qkv=torch.tensor([[[1.,2.],[3.,4.]]],dtype=torch.bfloat16),
            cos_sin=torch.tensor([[.8,.6]],dtype=torch.bfloat16),heads=1,eps=1e-5)
        before={n:f.tensor_fact(v) for n,v in actual.items() if isinstance(v,torch.Tensor)}
        control=dict(actual,cos_sin=torch.tensor([[1.,0.]],dtype=torch.bfloat16))
        # CPU fixture only: actual/reference outputs are deliberately different.
        # NPU authority requires real fused calls plus parent/writer/reader joins.
        key=actual['qkv']*2;pre=actual['qkv'].clone()
        return schema,actual,control,key,pre,before

    def test_real_quant_consumes_reference_and_writer_uses_same_bytes(self):
        for granularity in ('token','head'):
            for format in ('integer','floating'):
                args=self.fixture();p=f.reference(*args);key,pre=args[3:5]
                out,valid=key_quant(key,granularity=granularity,format=format,pre_rope=pre)
                q=f.quantized(p,key,pre,out,valid,granularity=granularity,format=format)
                w=f.writer(p,q,torch.where(valid,out,key),baseline=False)
                self.assertFalse(w['binding_granted']);self.assertFalse(w['real_cache_reader_proven'])
                self.assertFalse(w['recovery_proven'])
                wrong=key_quant(key,granularity=granularity,format=format)[0]
                self.assertFalse(torch.equal(wrong,out))
                with self.assertRaisesRegex(ValueError,'WRITER_BYTES'):f.writer(p,q,wrong,baseline=False)

    def test_private_reference_cannot_replace_real_baseline_writer(self):
        args=self.fixture();p=f.reference(*args);key,pre=args[3:5]
        self.assertTrue(f.writer(p,None,key,baseline=True)['baseline'])
        with self.assertRaisesRegex(ValueError,'BASELINE_WRITER_JOIN'):f.writer(p,None,pre,baseline=True)

    def test_wrong_reference_region_and_changed_original_inputs_rejected(self):
        args=self.fixture();p=f.reference(*args);key,pre=args[3:5]
        out,valid=key_quant(key,granularity='head',format='integer',pre_rope=pre)
        with self.assertRaisesRegex(ValueError,'QUANT_INPUT_JOIN'):
            f.quantized(p,key,pre.clone(),out,valid,granularity='head',format='integer')
        args[1]['qkv'].add_(1)
        with self.assertRaisesRegex(ValueError,'INPUT_CHANGED'):f.reference(*args)

    def test_only_identity_rotation_may_differ_and_validity_is_required(self):
        for defect in ('identity','scalar','tensor','alias'):
            args=list(self.fixture())
            if defect=='identity':args[2]['cos_sin'][0,1]=1
            if defect=='scalar':args[2]['heads']=2
            if defect=='tensor':args[2]['qkv']=args[1]['qkv'].clone()
            if defect=='alias':args[4]=args[3]
            with self.assertRaises(ValueError):f.reference(*args)
        args=self.fixture();p=f.reference(*args);key,pre=args[3:5]
        with self.assertRaisesRegex(ValueError,'QUANT_REFUSED'):
            f.quantized(p,key,pre,key,torch.tensor(False),granularity='token',format='integer')

    def test_input_write_and_incomplete_schema_are_rejected(self):
        args=list(self.fixture());args[0]=torch._C.parse_schema('test::rotary(Tensor(a!) qkv, Tensor cos_sin, int heads, float eps) -> Tensor')
        with self.assertRaisesRegex(ValueError,'MUTATING_SCHEMA'):f.reference(*args)
        args=list(self.fixture());args[2].pop('eps')
        with self.assertRaisesRegex(ValueError,'ARGUMENT_COVERAGE'):f.reference(*args)
