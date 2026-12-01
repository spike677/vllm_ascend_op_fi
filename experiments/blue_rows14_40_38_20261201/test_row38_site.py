import unittest
from types import SimpleNamespace as NS
import torch
from fault_injection.engines.region_lease import RegionLeases
from fault_injection.engines.collective_quant_error import quantize_dequantize
from fault_injection.sites.collective38 import Collective38Site

class CollectiveOperandTests(unittest.TestCase):
    def make(self,backend=None):
        leases=RegionLeases('cpu-owner',1,stream=lambda:0,complete=lambda s:None)
        site=Collective38Site(None,NS(input_batch=NS(req_ids=['live'])),fault=True,region_leases=leases)
        site.group={'ranks':[0,1],'world_size':2};site.sites=['tp'];site.original=backend or (lambda x:x.mul_(2))
        site.enter();return site,leases

    def test_inplace_backend_output_survives_private_input_restore(self):
        site,leases=self.make();x=torch.linspace(-1,3,32,dtype=torch.bfloat16);original=x.clone()
        q,_=quantize_dequantize(x);y=site.reduce(x)
        self.assertTrue(torch.equal(y,q*2));self.assertTrue(torch.equal(x,original));self.assertEqual(leases.count(),0)
        event=site.events[-1]
        self.assertEqual(event['before_sha256'],event['restored_sha256']);self.assertTrue(event['consumed'])
        self.assertGreater(event['paired_reference']['changed_elements'],0)
        site.finish_forward()

    def test_source_contract_drift_retains_lease_without_writeback(self):
        site,leases=self.make(lambda x:x*2)
        x=torch.linspace(-1,3,32,dtype=torch.bfloat16);old=x.clone()
        with self.assertRaisesRegex(RuntimeError,'INPLACE_CONTRACT'):site.reduce(x)
        self.assertEqual(leases.count(),1);self.assertTrue(torch.equal(old,x))
        with self.assertRaisesRegex(RuntimeError,'LEASES_REMAIN'):site.close()

    def test_pair_only_first_call_each_forward_and_counts_each_hit(self):
        calls=[]
        def backend(x):calls.append(x.clone());return x.mul_(2)
        site,leases=self.make(backend)
        x=torch.linspace(-1,3,32,dtype=torch.bfloat16)
        for unused in range(3):site.reduce(x)
        site.finish_forward();site.enter();site.reduce(x);site.finish_forward()
        self.assertEqual(len(calls),6)
        self.assertEqual([e['ordinal'] for e in site.events],[1,2,3,1])
        self.assertEqual(sum('paired_reference' in e for e in site.events),2)
        self.assertEqual(leases.count(),0)

    def test_unknown_mode_and_layer_fail_before_hooks(self):
        for kw in [dict(mode='fp16'),dict(target_layer='fake')]:
            with self.assertRaises(RuntimeError):Collective38Site(None,None,fault=True,region_leases=None,**kw)

if __name__=='__main__':unittest.main()
