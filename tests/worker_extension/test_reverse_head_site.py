import unittest
from types import SimpleNamespace as NS
import torch
from fault_injection.sites.reverse_matmul import ReverseHeadSite
from fault_injection.engines.region_lease import RegionLeases,exact

LIB=torch.library.Library('dcat_head_test','DEF')
LIB.define('linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor')
LIB.impl('linear',lambda input,weight,bias=None:torch.nn.functional.linear(input,weight,bias),'CPU')

class Head(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.randn(8,64,dtype=torch.bfloat16))
class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.head=Head();self.original=None
    def forward(self,x):return x+1
    def compute_logits(self,x):
        self.original=torch.ops.dcat_head_test.linear(x,self.head.weight)
        return self.original.clone()
class Site(ReverseHeadSite):
    operator='dcat_head_test::linear'
    def candidate(self,module):return isinstance(module,Head)

class HeadTests(unittest.TestCase):
    def test_actual_linear_and_downstream_read_two_owners(self):
        torch.manual_seed(4)
        with torch.inference_mode():
            m=Model();x=torch.randn(3,64,dtype=torch.bfloat16);before=x.clone()
            normal=m.compute_logits(m(x));weight=m.head.weight.clone()
            for owner in ('a','b'):
                leases=RegionLeases(owner,1,stream=lambda:0,complete=lambda s:None)
                s=Site(m,NS(input_batch=NS(req_ids=['r'])),fault=True,region_leases=leases)
                s.install();out=m.compute_logits(m(x));s.finish_forward();s.close()
                e=s.events[0];self.assertTrue(e['full_range_control_exact']);self.assertTrue(e['consumed'])
                self.assertTrue(exact(m.original,normal));self.assertTrue(exact(out[:-1],normal[:-1]))
                self.assertTrue(exact(out[-1,1:],normal[-1,1:]));self.assertTrue(exact(x,before))
                self.assertTrue(exact(m.head.weight,weight));self.assertEqual(leases.count(),0)
                self.assertEqual(e['before_sha256'],e['restored_sha256'])
    def test_missing_logits_does_not_pass_on_model_return(self):
        m=Model();leases=RegionLeases('a',1,stream=lambda:0,complete=lambda s:None)
        s=Site(m,NS(input_batch=NS(req_ids=['r'])),fault=True,region_leases=leases);s.install()
        try:
            m(torch.ones(1,64,dtype=torch.bfloat16))
            with self.assertRaisesRegex(RuntimeError,'CONSUMER_UNPROVEN'):s.finish_forward()
        finally:
            if s.active:s.mode.__exit__(None,None,None);s.active=False
            s.close()
