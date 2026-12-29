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

class MetadataConsumer(unittest.TestCase):
    def test_shape_only_helper_is_not_consumer_or_restore_boundary(self):
        from fault_injection.sites.mlp_output import MlpReadMode
        from unittest.mock import patch
        lib=torch.library.Library('dcat_mlp_meta','DEF')
        lib.define('metadata(Tensor x, Tensor residual) -> Tensor')
        lib.impl('metadata',lambda x,residual:residual,'CPU')
        with torch.inference_mode():
            x=torch.arange(12,dtype=torch.bfloat16).reshape(3,4);original=x.clone();residual=torch.ones_like(x)
            leases=RegionLeases('meta',1,stream=lambda:0,complete=lambda s:None)
            site=NS(region_leases=leases,parents=[]);mode=MlpReadMode(site)
            event=dict(consumed=False,restored=False)
            mode.watch(x[-1],event,inject=True,replacement=lambda t:torch.zeros_like(t))
            with patch.object(MlpReadMode,'metadata_operator','dcat_mlp_meta::metadata'),patch.object(mode,'audit_metadata_source'):
                with mode:
                    r=torch.ops.dcat_mlp_meta.metadata(x,residual)
                    self.assertFalse(event['consumed']);self.assertEqual(leases.count(),1)
                    output=x+r
            self.assertTrue(event['consumed'] and event['restored']);self.assertEqual(event['consumer_operator'],'aten::add')
            self.assertTrue(exact(x,original));self.assertTrue(torch.equal(output[-1],residual[-1]))
