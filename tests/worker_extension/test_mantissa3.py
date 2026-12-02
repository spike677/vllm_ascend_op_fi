import unittest
import torch
from fault_injection.engines.mantissa3 import act_fn_output_mantissa3_round, reference_cpu


class Mantissa3(unittest.TestCase):
    def test_every_bf16_encoding_against_independent_integer_reference(self):
        bits = torch.arange(-32768,32768,dtype=torch.int32).to(torch.int16)
        x = bits.view(torch.bfloat16).reshape(256,256)
        original = bits.clone()
        actual = act_fn_output_mantissa3_round(x).view(torch.int16)
        expected = reference_cpu(x).view(torch.int16)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(bits, original))
        nonfinite = ((bits.to(torch.int32) & 32640) == 32640)
        self.assertTrue(torch.equal(actual.flatten()[nonfinite],bits[nonfinite]))
        finite = ~nonfinite
        self.assertTrue(torch.equal(actual.flatten()[finite].to(torch.int32) & 15,torch.zeros(int(finite.sum()),dtype=torch.int32)))

    def test_ties_carry_subnormal_signed_zero_and_overflow(self):
        raw=[0,32768,8,24,120,0x3f88,0x3f98,0x7f7f,0xff7f,0x7fc1,0xffa5]
        signed=lambda v:v if v<32768 else v-65536
        x=torch.tensor([signed(v) for v in raw],dtype=torch.int16).view(torch.bfloat16)
        expected=[0,32768,0,32,128,0x3f80,0x3fa0,0x7f80,0xff80,0x7fc1,0xffa5]
        self.assertEqual(act_fn_output_mantissa3_round(x).view(torch.int16).tolist(),[signed(v) for v in expected])
        with self.assertRaisesRegex(ValueError,'BF16_REQUIRED'):
            act_fn_output_mantissa3_round(torch.ones(2))

    def test_explicit_route_and_no_free_strength(self):
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
        self.assertEqual(ExternalFaultConfig(3,'act_fn_output_mantissa3_round').mechanism,'3.act_fn_output_mantissa3_round')
        with self.assertRaises(ValueError):ExternalFaultConfig(3,'act_fn_output_mantissa2_round')
