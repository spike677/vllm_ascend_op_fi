import unittest
from types import SimpleNamespace as NS
import torch
from fault_injection.sites.mlp_output import MlpOutputRowsSite
from fault_injection.engines.region_lease import RegionLeases,exact

class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__();self.gate_up_proj=torch.nn.Linear(4,8,bias=False,dtype=torch.bfloat16)
        self.act_fn=torch.nn.SiLU();self.down_proj=torch.nn.Linear(4,4,bias=False,dtype=torch.bfloat16)
    def forward(self,x):
        g,u=self.gate_up_proj(x).chunk(2,-1)
        return self.down_proj(self.act_fn(g)*u)
class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.mlp=MLP();self.saved=None
    def forward(self,x):self.saved=self.mlp(x);return self.saved+x

class Rows(unittest.TestCase):
    def test_actual_mlp_return_and_residual_reader_two_owners(self):
        torch.manual_seed(42)
        with torch.inference_mode():
            m=Model();x=torch.randn(3,4,dtype=torch.bfloat16);normal=m(x);before=x.clone()
            for owner in ('a','b'):
                leases=RegionLeases(owner,1,stream=lambda:0,complete=lambda s:None)
                site=MlpOutputRowsSite(m,NS(input_batch=NS(req_ids=['r'])),fault=True,region_leases=leases)
                site.install();out=m(x);site.finish_forward();site.close()
                self.assertTrue(exact(out[-1],x[-1]));self.assertTrue(exact(out[:-1],normal[:-1]))
                self.assertTrue(exact(x,before));self.assertEqual(leases.count(),0)
                e=site.events[0];self.assertEqual(e['consumer_operator'],'aten::add')
                self.assertEqual(e['before_sha256'],e['restored_sha256'])
                self.assertGreater(e['paired_output']['changed_elements'],0)
                self.assertTrue(exact(m(x),normal))
    def test_non_mlp_target_is_rejected(self):
        leases=RegionLeases('a',1,stream=lambda:0,complete=lambda s:None)
        site=MlpOutputRowsSite(torch.nn.Identity(),None,fault=True,region_leases=leases)
        with self.assertRaisesRegex(RuntimeError,'NO_NATURAL_DENSE_CANDIDATE'):site.install()
        site.close()
