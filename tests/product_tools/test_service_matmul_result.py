import unittest
import torch

from fault_injection.b3.service_matmul_ops import cancellation
from fault_injection.b3.service_matmul_result import boundary_counts, classify_outputs, verify_pair


class ProjectionResultTests(unittest.TestCase):
    def test_full_operands_and_controls(self):
        for grouped in (False,True):
            p=cancellation(2048,pattern='half')
            x=torch.full((2,3,2048) if grouped else (2,2048),2.**59,dtype=torch.bfloat16)
            w=torch.full((3,2048,9) if grouped else (513,2048),2.**59,dtype=x.dtype)
            w[:,1024:]*=-1
            r=verify_pair(x,w,p,grouped=grouped)
            self.assertTrue(r['reference_prefix_exceeds_fp32'])
            self.assertEqual(r['exact_dot'],0)
            w.flatten()[-1]=0
            with self.assertRaisesRegex(ValueError,'RIGHT_DRIFT'):
                verify_pair(x,w,p,grouped=grouped)
            x.flatten()[0]=float('nan')
            with self.assertRaisesRegex(ValueError,'LEFT_DRIFT'):
                verify_pair(x,w,p,grouped=grouped)

    def test_first_nonfinite_boundary(self):
        finite=torch.ones(3,dtype=torch.bfloat16)
        anomalies=torch.tensor([float('inf'),-float('inf'),float('nan')],dtype=finite.dtype)
        result=classify_outputs(finite,anomalies,anomalies.clone(),transport='gather_slice')
        self.assertEqual(result['first_nonfinite'],'local_output')
        self.assertEqual(result['received']['nan'],1)
        self.assertFalse(result['accumulator_proven'])
        result=classify_outputs(finite,finite,anomalies,transport='sum')
        self.assertEqual(result['first_nonfinite'],'after_sum')
        self.assertFalse(result['accumulator_proven'])
        self.assertIsNone(classify_outputs(finite,finite,finite,transport='sum')['first_nonfinite'])
        with self.assertRaisesRegex(ValueError,'BASELINE_NONFINITE'):
            classify_outputs(anomalies,finite,finite,transport='sum')

    def test_bit_equality_and_compensating_permutation(self):
        a=torch.tensor([0.,-0.,1.,-1.],dtype=torch.bfloat16)
        b=a.flip(0)
        self.assertEqual(boundary_counts(a),boundary_counts(b))
        with self.assertRaisesRegex(ValueError,'GATHER_BITS'):
            classify_outputs(a,a,b,transport='gather_slice')
        with self.assertRaisesRegex(ValueError,'GATHER_BITS'):
            classify_outputs(a,a,a.abs().copysign(torch.tensor([1.,1.,1.,-1.],dtype=a.dtype)),
                             transport='gather_slice')
