import unittest
import torch
from fault_injection.engines.persistent_parameters import transform,lm_head_rows,backup_bytes


class Parameters(unittest.TestCase):
    def test_all_int8_values_independent_reference_and_no_wrap(self):
        x=torch.arange(-128,128,dtype=torch.int16).to(torch.int8);before=x.clone()
        expected=torch.tensor([min(127,int(v)+1) for v in x],dtype=torch.int8)
        self.assertTrue(torch.equal(transform(x,'weight_faulty_requant'),expected))
        expected=torch.tensor([int(v)^1 for v in x],dtype=torch.int8)
        for variant in ('weight_param_perturb','parameter_perturb'):
            self.assertTrue(torch.equal(transform(x,variant),expected))
        self.assertTrue(torch.equal(x,before))

    def test_float_variants_distinct_and_dtype_preserved(self):
        x=torch.tensor([0.,.01,-3.],dtype=torch.float32)
        for name,expected in [('weight_faulty_requant',x+1),('weight_param_perturb',x*1.0009765625),('parameter_perturb',x+.001)]:
            y=transform(x,name);self.assertEqual(y.dtype,x.dtype);self.assertTrue(torch.equal(y,expected))
        with self.assertRaises(ValueError):transform(x,'unknown')
        with self.assertRaises(ValueError):transform(torch.tensor([float('nan')]),'parameter_perturb')

    def test_vocab_owner_no_synthetic_write_on_other_rank(self):
        w=torch.zeros(16,3,dtype=torch.bfloat16)
        self.assertEqual(lm_head_rows(w,vocab_start=0,vocab_end=16),(10,11,12))
        self.assertEqual(lm_head_rows(w,vocab_start=16,vocab_end=32),())
        with self.assertRaisesRegex(ValueError,'SPLIT'):lm_head_rows(w,vocab_start=0,vocab_end=12)
        with self.assertRaisesRegex(ValueError,'TIED'):lm_head_rows(w,vocab_start=0,vocab_end=16,tied=True)

    def test_backup_includes_derived_copies_and_exact_boundary(self):
        # Meta tensors validate arithmetic without allocating hundreds of MiB.
        body=torch.empty(128*1024*1024,dtype=torch.int8,device='meta')
        derived=torch.empty_like(body)
        self.assertEqual(backup_bytes([body,derived]),256*1024*1024)
        with self.assertRaisesRegex(ValueError,'256_MIB'):backup_bytes([body,derived,torch.empty(1)])
        self.assertEqual(backup_bytes([body[:1]]),128*1024*1024)


if __name__=='__main__':unittest.main()
