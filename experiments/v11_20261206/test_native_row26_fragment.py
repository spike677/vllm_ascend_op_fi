import unittest
import torch
from fault_injection.b3.native_row26_fragment import fia,residual,replacement,reader


class Native26FragmentTests(unittest.TestCase):
    def setUp(self):
        self.geometry=dict(source_columns=3072,residual_columns=5120)
        self.source=torch.arange(2*3072,dtype=torch.float32).to(torch.bfloat16).reshape(2,12,256)
        self.target=torch.full((2,5120),0.5,dtype=torch.bfloat16)
    def test_all_rows_prefix_and_unchanged_suffix(self):
        flat=fia(self.source,2,self.geometry);before=self.target.clone();actual=self.target.clone();actual[:,:3072]=flat
        proof=replacement(flat,self.target,actual,self.geometry)
        self.assertEqual(proof['rows'],2);self.assertEqual(proof['max_rows'],3276)
        self.assertTrue(torch.equal(self.target,before))
        actual[0,-1]=3
        with self.assertRaisesRegex(ValueError,'PREFIX_SUFFIX_BYTES'):replacement(flat,self.target,actual,self.geometry)
    def test_rows_width_alias_and_budget_refused(self):
        for count in (1,3,3277):
            with self.subTest(count=count),self.assertRaises(ValueError):fia(self.source,count,self.geometry)
        with self.assertRaisesRegex(ValueError,'RESIDUAL_LAYOUT'):residual(fia(self.source,2,self.geometry),self.target[:,:3072],self.geometry)
        with self.assertRaisesRegex(ValueError,'PRIVATE_REPLACEMENT'):replacement(fia(self.source,2,self.geometry),self.target,self.target,self.geometry)
    def test_dynamic_shape_and_geometry_forgery(self):
        for src,dst in ((384,768),(1536,5120),(2048,2048)):
            geometry=dict(source_columns=src,residual_columns=dst)
            value=torch.full((3,src),2,dtype=torch.bfloat16);target=torch.ones((3,dst),dtype=torch.bfloat16)
            flat=fia(value,3,geometry);actual=target.clone();actual[:,:src]=flat
            proof=replacement(flat,target,actual,geometry)
            self.assertEqual(proof['max_rows'],(32<<20)//(dst*2))
            self.assertEqual(proof['source_columns'],src);self.assertEqual(proof['residual_columns'],dst)
            with self.assertRaises(ValueError):fia(value,3,dict(source_columns=src//2,residual_columns=dst))
            with self.assertRaises(ValueError):replacement(flat,target,actual,dict(source_columns=src,residual_columns=dst//2))

    def test_consumer_alias_and_return_alias_rejected(self):
        schema=torch._C.parse_schema('test::norm(Tensor x, Tensor residual) -> Tensor')
        other=torch.zeros_like(self.target)
        self.assertEqual(reader(schema,(other,self.target),{},self.target,other)['parameter'],'residual')
        with self.assertRaisesRegex(ValueError,'RETURN_ALIAS'):reader(schema,(other,self.target),{},self.target,self.target)
        writable=torch._C.parse_schema('test::norm(Tensor x, Tensor(a!) residual) -> Tensor')
        with self.assertRaisesRegex(ValueError,'READER_SCHEMA'):reader(writable,(other,self.target),{},self.target,other)


if __name__=='__main__':unittest.main()
