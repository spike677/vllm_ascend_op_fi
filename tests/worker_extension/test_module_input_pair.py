import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import torch
from fault_injection.sites.module_input import PairedModuleInputSite,PairedQuantInputMode
from fault_injection.engines.region_lease import RegionLeases,exact

LIB=torch.library.Library('dcat_input_test','DEF')
LIB.define('dynamic(Tensor x) -> (Tensor, Tensor)')
def quant(x):
    scale=x.float().abs().amax(dim=1).clamp(min=1e-12)/127
    return torch.round(x.float()/scale[:,None]).clamp(-127,127).to(torch.int8),scale
LIB.impl('dynamic',quant,'CPU')

class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__();self.quant_method=object();self.input_size=self.output_size=4
        self.weight=torch.nn.Parameter(torch.eye(4,dtype=torch.bfloat16))
    def forward(self,x):
        q,scale=torch.ops.dcat_input_test.dynamic(x)
        return (q.float()*scale[:,None]).to(torch.bfloat16)@self.weight
class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.proj=Projection()
    def forward(self,x):return self.proj(x)+1


class Pair(unittest.TestCase):
    def test_actual_quant_result_pair_request_owner_and_restoration(self):
        with patch.object(PairedQuantInputMode,'operator','dcat_input_test::dynamic'),torch.inference_mode():
            model=Model();x=torch.arange(1,13,dtype=torch.bfloat16).reshape(3,4)
            before=x.clone();normal=model(x)
            for owner in ('a','b'):
                leases=RegionLeases(owner,1,stream=lambda:0,complete=lambda s:None)
                site=PairedModuleInputSite(model,NS(input_batch=NS(req_ids=['real-request'])),fault=True,region_leases=leases)
                site.install();out=model(x);site.finish_forward();site.close()
                e=site.events[0]
                self.assertTrue(e['actual_dynamic_quant_pair']);self.assertEqual(e['request_ids'],['real-request'])
                self.assertGreater(e['paired_output']['quantized']['changed_elements'],0)
                self.assertTrue(e['whole_input_restored']);self.assertTrue(exact(x,before));self.assertEqual(leases.count(),0)
                self.assertFalse(exact(out,normal));self.assertTrue(exact(out[:-1],normal[:-1]));self.assertTrue(exact(model(x),normal))


if __name__=='__main__':unittest.main()
