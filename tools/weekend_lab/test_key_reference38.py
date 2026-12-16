import unittest
import torch

from fault_injection.b3.service_key_reference import key_reference


class BitChecks(unittest.TestCase):
    def test_zero_sign_and_nonzero(self):
        # maxabs=112, step=1. Nearest even, then saturation.
        src=torch.tensor([-0.25,-0.5,0.25,-1.5,2.5,112],dtype=torch.bfloat16)
        z=torch.tensor([-0.,-0.,0.,-2.,2.,7.],dtype=src.dtype)
        ref=key_reference(src,z,16)
        self.assertEqual(ref['key'],ref['actual'])
        self.assertNotEqual(ref['key'],ref['positive_zero_key'])
        self.assertEqual((ref['half_ties'],ref['negative_zero_codes']),(3,2))
        z[:2]=0.
        got=key_reference(src,z,16)
        self.assertEqual(got['actual'],ref['positive_zero_key'])
        self.assertEqual((got['changed_zero_signs'],got['numeric_mismatches']),(2,0))
        z[4]=3.
        wrong=key_reference(src,z,16)
        self.assertEqual((wrong['other_bit_mismatches'],wrong['numeric_mismatches']),(1,1))

    def test_joint_prefix(self):
        src=torch.zeros(512,dtype=torch.bfloat16)
        src[448:]=112.
        out=src.clone()
        out[448:]=7.
        a=key_reference(src,out,16,first=448)
        self.assertTrue(a['prefix_unchanged'])
        self.assertEqual(a['key'],a['actual'])
        out[0]=-0.
        b=key_reference(src,out,16,first=448)
        self.assertFalse(b['prefix_unchanged'])
        self.assertNotEqual(b['actual'],b['positive_zero_key'])
        with self.assertRaises(ValueError):
            key_reference(src,out.float(),16,first=448)
