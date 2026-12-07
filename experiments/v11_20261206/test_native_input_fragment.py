import unittest
import torch
from fault_injection.b3.native_input_fragment import mapping


class NativeInputFragmentTests(unittest.TestCase):
    def test_exact_region_and_multichunk_layout(self):
        a=torch.zeros((128,5120),dtype=torch.bfloat16);b=torch.ones_like(a)
        proof=mapping(a,b,128)
        self.assertEqual(proof['bytes'],128*5120*2);self.assertEqual(proof['chunks'],2)
        self.assertNotEqual(proof['source_sha256'],proof['target_sha256'])

    def test_alias_wrong_rows_dtype_stride_and_budget_refuse(self):
        a=torch.zeros((2,5120),dtype=torch.bfloat16);b=torch.ones_like(a)
        for source,target,count in ((a,a,2),(a,b,1),(a,b.float(),2),(a[:,::2],b[:,::2],2),
                (torch.empty((3277,5120),dtype=torch.bfloat16),torch.empty((3277,5120),dtype=torch.bfloat16),3277)):
            with self.assertRaises(ValueError):mapping(source,target,count)


if __name__=='__main__':unittest.main()
