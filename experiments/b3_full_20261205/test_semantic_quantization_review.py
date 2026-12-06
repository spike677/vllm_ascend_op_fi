import unittest
import torch
from semantic_quantization_review import review


class SemanticTests(unittest.TestCase):
    def check(self,x,n,q):
        return review(torch.tensor(x,dtype=torch.float64),ideal_scale=torch.tensor(1.,dtype=torch.float64),device_scale=torch.tensor(1.),device_normalized=torch.tensor(n,dtype=torch.float32),device_code=torch.tensor(q),lo=-128,hi=127)

    def test_one_level_only_near_half_integer_and_never_satisfies_bytes(self):
        result=self.check([-63.5],[-63.499996],[-63])
        self.assertEqual(result['boundary_differences'],1);self.assertFalse(result['byte_gate_satisfied'])
        with self.assertRaisesRegex(ValueError,'4_ULP'):self.check([-63.2],[-63.6],[-64])
        with self.assertRaisesRegex(ValueError,'DEVICE_CODE'):self.check([-63.5],[-63.499996],[-62])

    def test_saturation_zero_scale_and_nonfinite_scope(self):
        self.check([-1000,1000],[-1000,1000],[-128,127])
        result=review(torch.zeros(2),ideal_scale=torch.tensor(0.),device_scale=torch.tensor(0.),device_normalized=torch.zeros(2),device_code=torch.zeros(2),lo=-7,hi=7)
        self.assertEqual(result['boundary_differences'],0)
        with self.assertRaisesRegex(ValueError,'FINITE'):self.check([float('nan')],[0],[0])

    def test_scale_error_and_fp8_not_covered_by_uniform_stage(self):
        with self.assertRaisesRegex(ValueError,'SCALE_2_ULP'):
            review(torch.ones(1),ideal_scale=torch.tensor(1.),device_scale=torch.tensor(1.01),device_normalized=torch.ones(1),device_code=torch.ones(1),lo=-7,hi=7)
        with self.assertRaisesRegex(ValueError,'SCOPE'):
            review(torch.ones(1),ideal_scale=torch.tensor(1.),device_scale=torch.tensor(1.),device_normalized=torch.ones(1),device_code=torch.ones(1),lo=-7,hi=7,rounding='fp8')
