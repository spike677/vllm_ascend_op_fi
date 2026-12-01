import unittest
import numpy as np
from tensor_evidence import compare,decode
class TensorEvidenceTest(unittest.TestCase):
 def test_finite_elementwise(self):
  a=np.array([1.,2.,3.],dtype='<f4');b=np.array([1.,4.,2.],dtype='<f4')
  r=compare(a.tobytes(),b.tobytes(),dict(dtype='torch.float32',shape=[3]))
  self.assertEqual(r['changed_elements'],2);self.assertEqual(r['max_abs_diff'],2);self.assertEqual(r['mean_abs_diff'],1)
 def test_nan_is_not_zero_error(self):
  a=np.array([1.,2.],dtype='<f4');b=np.array([np.nan,np.inf],dtype='<f4')
  r=compare(a.tobytes(),b.tobytes(),dict(dtype='torch.float32',shape=[2]))
  self.assertEqual(r['changed_elements'],2);self.assertIsNone(r['max_abs_diff']);self.assertIsNone(r['mean_abs_diff']);self.assertEqual(r['finite_pairs'],0)
 def test_bfloat_and_signed_zero(self):
  a=np.array([0x3f80,0],dtype='<u2');b=np.array([0x3f80,0x8000],dtype='<u2')
  self.assertEqual(decode(a.tobytes(),'torch.bfloat16').tolist(),[1.,0.])
  r=compare(a.tobytes(),b.tobytes(),dict(dtype='torch.bfloat16',shape=[2]))
  self.assertEqual(r['changed_elements'],0);self.assertEqual(r['bit_changed_elements'],1);self.assertFalse(r['bytes_equal'])
