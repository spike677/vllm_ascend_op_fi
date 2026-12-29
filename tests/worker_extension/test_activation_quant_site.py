import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.engines.region_lease import RegionLeases,exact
from fault_injection.engines.activation_quant import quantize
from fault_injection.sites.activation_quant import ActivationQuantSite


class QuantConsumer(unittest.TestCase):
    def setup_site(self,variant='rounding_trunc',fault=True):
        self.npu=patch.object(torch,'npu',NS(current_stream=lambda:'stream'),create=True)
        self.npu.start();self.addCleanup(self.npu.stop)
        self.completions=[]
        self.leases=RegionLeases('owner',1,stream=lambda:'stream',complete=self.completions.append)
        self.site=ActivationQuantSite(None,NS(input_batch=NS(req_ids=['actual-request'])),fault=fault,
            region_leases=self.leases,variant=variant,scale_multiplier=.5 if variant=='saturation' else 1.)
        self.site.actual_rows=lambda:2
        self.site.forward_calls=[{}]
        x=torch.tensor([[1.9,-1.9,2.5,127.],[.1,.3,-.1,-.3]],dtype=torch.bfloat16)
        scale=torch.tensor([1.,.1]);q,_,_=quantize(x,scale,rounding='nearest_even')
        w=torch.tensor([[1,2],[3,-1],[1,1],[1,-1]],dtype=torch.int8);ws=torch.tensor([.3,.4])
        c=dict(x=x,quant=(q,scale),stream='stream',name='model.layers.0.gate_up_proj')
        self.seen=[]
        def qmm(q,w,ws,**kw):
            self.seen.append((q.clone(),kw['pertoken_scale'].clone()))
            return ((q.float()@w.float())*kw['pertoken_scale'][:,None]*ws[None,:]).to(torch.bfloat16)
        self.site.real_qmm=qmm
        return c,q,w,ws,dict(pertoken_scale=scale,output_dtype=torch.bfloat16)

    def test_real_consumer_gets_changed_values_originals_restore_exactly(self):
        for variant in ('rounding_trunc','saturation'):
            with self.subTest(variant=variant):
                c,q,w,ws,kwargs=self.setup_site(variant)
                originals=[t.clone() for t in (c['x'],q,w,ws,kwargs['pertoken_scale'])]
                result=self.site.qmm(c,q,w,ws,kwargs)
                self.assertEqual(len(self.seen),2)
                self.assertFalse(exact(self.seen[0][0],self.seen[1][0]))
                self.assertTrue(all(exact(a,b) for a,b in zip(originals,(c['x'],q,w,ws,kwargs['pertoken_scale']))))
                self.assertEqual(self.leases.count(),0)
                e=self.site.events[-1]
                self.assertTrue(e['applied'] and e['consumed'] and e['restored']);self.assertFalse(e['failed'])
                self.assertGreater(e['paired_output']['changed_elements'],0)
                self.assertEqual(e['consumer_operator'],'npu::npu_quant_matmul')
                self.assertTrue(self.completions)

    def test_consumer_failure_cannot_claim_restoration_or_zero_resources(self):
        c,q,w,ws,kwargs=self.setup_site();original=self.site.real_qmm
        def failing(*a,**kw):
            if self.seen:raise RuntimeError('consumer_failure')
            return original(*a,**kw)
        self.site.real_qmm=failing
        with self.assertRaisesRegex(RuntimeError,'consumer_failure'):self.site.qmm(c,q,w,ws,kwargs)
        e=self.site.events[-1]
        self.assertTrue(e['failed']);self.assertTrue(e['applied'])
        self.assertFalse(e['consumed']);self.assertFalse(e['restored']);self.assertEqual(self.leases.count(),2)

    def test_wrong_pair_or_padding_never_injects(self):
        c,q,w,ws,kwargs=self.setup_site()
        with self.assertRaisesRegex(RuntimeError,'JOIN_UNPROVEN'):self.site.qmm(c,q.clone(),w,ws,kwargs)
        self.site.actual_rows=lambda:1
        with self.assertRaisesRegex(RuntimeError,'PADDING_UNPROVEN'):self.site.qmm(c,q,w,ws,kwargs)
        self.assertEqual(self.leases.count(),0);self.assertEqual(self.seen,[])

    def test_normal_does_not_recompute_or_write(self):
        c,q,w,ws,kwargs=self.setup_site(fault=False)
        self.site.qmm(c,q,w,ws,kwargs)
        self.assertEqual(len(self.seen),1);self.assertFalse(self.site.events[0]['applied'])
        self.assertEqual(self.leases.count(),0)


if __name__=='__main__':unittest.main()
