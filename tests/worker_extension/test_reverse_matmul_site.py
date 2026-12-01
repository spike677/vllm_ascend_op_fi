import sys,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.engines.region_lease import RegionLeases,exact
from fault_injection.sites.reverse_matmul import ReverseMatmulSite


class UnquantizedLinearMethod:pass
class AscendW8A8DynamicLinearMethod:pass
class Column(torch.nn.Module):
    def __init__(self,quantized=False):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor([[256.,-256.,1.,.5]],dtype=torch.bfloat16))
        self.bias=None;self.skip_bias_add=True;self.gather_output=False
        self.quant_method=AscendW8A8DynamicLinearMethod() if quantized else UnquantizedLinearMethod()
    def forward(self,x):return x@self.weight.T
class Model(torch.nn.Module):
    def __init__(self,quantized=False):super().__init__();self.proj=Column(quantized)
    def forward(self,x):return self.proj(x)+1


class Site(unittest.TestCase):
    def test_real_consumer_two_owners_and_originals_restore(self):
        with patch.dict(sys.modules,{'torch_npu':NS(get_npu_format=lambda t:2),
                'vllm.model_executor.layers.linear':NS(LinearBase=Column,ColumnParallelLinear=Column)}),torch.inference_mode():
            model=Model();x=torch.ones(2,4,dtype=torch.bfloat16);normal=model(x);weight=model.proj.weight.clone()
            for owner in ('first','second'):
                leases=RegionLeases(owner,1,stream=lambda:0,complete=lambda s:None)
                site=ReverseMatmulSite(model,NS(input_batch=NS(req_ids=['actual'])),fault=True,region_leases=leases)
                site.install();fault=model(x);site.finish_forward();site.close()
                self.assertFalse(exact(normal,fault));self.assertTrue(exact(fault[0],normal[0]))
                e=site.events[0];self.assertTrue(e['applied'] and e['consumed'] and e['restored'])
                self.assertEqual(e['consumer_operator'],'aten::add');self.assertTrue(e['full_range_control_exact'])
                self.assertEqual(leases.count(),0);self.assertTrue(exact(model.proj.weight,weight));self.assertTrue(exact(model(x),normal))

    def test_quantized_module_is_not_a_substitute(self):
        with patch.dict(sys.modules,{'torch_npu':NS(get_npu_format=lambda t:2),
                'vllm.model_executor.layers.linear':NS(LinearBase=Column,ColumnParallelLinear=Column)}),torch.inference_mode():
            model=Model(True);x=torch.ones(1,4,dtype=torch.bfloat16);normal=model(x)
            leases=RegionLeases('o',1,stream=lambda:0,complete=lambda s:None)
            site=ReverseMatmulSite(model,NS(input_batch=NS(req_ids=['actual'])),fault=True,region_leases=leases)
            site.install();out=model(x);site.finish_forward();site.close()
            self.assertTrue(exact(out,normal));self.assertFalse(site.events[0]['eligible']);self.assertEqual(leases.count(),0)


if __name__=='__main__':unittest.main()
