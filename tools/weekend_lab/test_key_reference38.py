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

    def test_capture_is_from_actual_quantizer(self):
        from fault_injection.b3.primitives import key_quant
        x=torch.tensor([[[-.25,0.1201171875,3.84375]]],dtype=torch.bfloat16)
        proof={}
        y,_=key_quant(x,granularity='token',format='integer',witness=proof)
        normal,_=key_quant(x,granularity='token',format='integer')
        self.assertTrue(torch.equal(normal.view(torch.int16),y.view(torch.int16)))
        ref=key_reference(x,y,16,lattice=proof)['lattice']
        self.assertEqual(ref['cpu_scale'],ref['device_scale'])
        self.assertNotEqual(ref['cpu_scale'],ref['reciprocal_scale'])
        self.assertEqual((ref['at_m32'],ref['invalid_writeback'],ref['first_difference']),(1,0,None))
        y[0,0,1]=0
        ref=key_reference(x,y,16,lattice=proof)['lattice']
        self.assertEqual((ref['first_difference']['index'],ref['invalid_writeback']),(1,1))
        self.assertEqual(ref['first_difference']['cpu_code'],4)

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
