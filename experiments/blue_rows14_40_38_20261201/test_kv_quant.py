import unittest,torch
from fault_injection.engines.kv_quant_loss import slot_intervals,quantize_key
class KVQuantTests(unittest.TestCase):
    def test_owned_intervals_never_cross_pages_or_include_holes(self):
        self.assertEqual(slot_intervals([126,127,128,130],128,3,{0,1}),[(0,126,128),(1,0,1),(1,2,3)])
        for slots in ([128],[1,1],[-1],[384]):
            with self.assertRaises(ValueError):slot_intervals(slots,128,3,{0})
    def test_all_formats_and_granularities_change_only_returned_values(self):
        x=torch.linspace(-3.1,2.7,512).reshape(2,2,128).to(torch.bfloat16);before=x.clone()
        for fmt in ('int8','fp8_e4m3'):
            for gran in ('per_token','per_head'):
                y,m=quantize_key(x,format=fmt,granularity=gran)
                self.assertEqual(y.dtype,x.dtype);self.assertTrue(torch.equal(x,before))
                self.assertGreater(m['changed_elements'],0);self.assertTrue(m['error_within_element_step'])
    def test_int8_exact_reference(self):
        x=torch.linspace(-1,4,64).reshape(2,2,16)
        step=x.abs().amax((-2,-1),keepdim=True)/127
        y,_=quantize_key(x)
        self.assertTrue(torch.equal(y,torch.round(x/step).clamp(-128,127)*step))
    def test_pre_rope_must_be_proven_and_clipping_cannot_hide_bound_failure(self):
        x=torch.linspace(-1,4,64).reshape(2,2,16)
        with self.assertRaisesRegex(ValueError,'UNPROVEN'):quantize_key(x,scale_source='pre_rope')
        with self.assertRaisesRegex(ValueError,'EXCEEDS'):quantize_key(x,scale_source='pre_rope',pre_rope=x*.01)
        y,m=quantize_key(x,scale_source='pre_rope',pre_rope=x.clone());self.assertTrue(m['error_within_element_step'])
    def test_zero_and_unknown_mode(self):
        for fmt in ('int8','fp8_e4m3'):
            y,m=quantize_key(torch.zeros(2,2,4),format=fmt);self.assertEqual(m['changed_elements'],0)
        with self.assertRaisesRegex(ValueError,'UNKNOWN'):quantize_key(torch.ones(2,2,4),format='bad')
class SaturationTests(unittest.TestCase):
    def test_approved_pre_rope_saturation_is_explicit_and_reference_exact(self):
        key=torch.tensor([[[-4.75,1.0,2.0]]],dtype=torch.bfloat16)
        pre=torch.full_like(key,3.953125)
        with self.assertRaisesRegex(ValueError,'EXCEEDS_QUANTIZATION_STEP'):
            quantize_key(key,scale_source='pre_rope',pre_rope=pre)
        output,m=quantize_key(key,scale_source='pre_rope',pre_rope=pre,allow_saturation=True)
        self.assertEqual(float(output[0,0,0]),-3.984375)
        self.assertEqual(m['saturated_elements'],1);self.assertEqual(m['step_bound_violations'],1)
        self.assertFalse(m['error_within_element_step']);self.assertTrue(m['non_saturation_error_within_step'])
        self.assertTrue(m['saturation_allowed'])
        with self.assertRaisesRegex(ValueError,'POLICY_UNREVIEWED'):quantize_key(key,allow_saturation=True)

if __name__=='__main__':unittest.main()
