import math
import unittest

import torch
from fault_injection.b3.quant_squeeze import Squeeze, Span, transform
from fault_injection.b3.quant_squeeze_evidence import measure
from fault_injection.b3.primitives import activation_quant


def pair(x):
    scale = x.float().abs().amax(dim=-1)/127.
    return torch.round(x.float()/scale[:,None]).clamp(-128,127).to(torch.int8),scale


class D032(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1.,-1.,2.,3.,-4.,5.,-6.,127.],
                               [0.,-1.,2.,3.,-4.,5.,-6.,-127.],
                               [1.,-1.,2.,3.,-4.,5.,-6.,127.*64]],dtype=torch.bfloat16)
        self.q,self.s = pair(self.x)
        self.spans = (Span('second',0,2),Span('first',2,3))

    def apply(self, spec, spans=None):
        return transform(self.x, self.q, self.s, spans or self.spans, spec)

    def test_identity(self):
        a,b,status = self.apply(Squeeze('control'))
        self.assertIs(a,self.q)
        self.assertIs(b,self.s)
        self.assertEqual(status,'CONTROL')

    def test_single_request_requant(self):
        for gain in (1.25,2,8,64,256):
            q,s,status = self.apply(Squeeze('requant_scale',gain),[Span('a',0,3)])
            self.assertIsNone(status)
            self.assertTrue(torch.equal(self.s*gain,s))
            self.assertTrue(torch.equal(q,torch.round(self.x.float()/s[:,None]).to(torch.int8)))
            self.assertTrue((q!=self.q).any().item())

    def test_real_outlier_reference(self):
        spec = Squeeze('outlier',64)
        inputs = [v.clone() for v in (self.x,self.q,self.s)]
        q,s,_ = self.apply(spec)
        # Independent reference. Only the final column is the largest here.
        enlarged = self.x.float().clone()
        enlarged[:,-1] *= 64
        expected,reference = pair(enlarged)
        self.assertTrue(torch.equal(s,reference))
        self.assertTrue(torch.equal(q,expected))
        self.assertEqual(q[1,-1].item(),-127)
        self.assertTrue(torch.equal(q[:,:-1],self.apply(Squeeze('requant_scale',64))[0][:,:-1]))
        self.assertFalse(torch.equal(q,self.apply(Squeeze('requant_scale',64))[0]))
        for old,actual in zip(inputs,(self.x,self.q,self.s)):
            self.assertTrue(torch.equal(old,actual))
        report = measure(self.x,self.q,self.s,q,s,self.spans,spec)
        first = report['per_request'][0]
        self.assertEqual(first['merged_normal_pairs'],42)
        self.assertEqual(first['normal_elements'],14)
        self.assertEqual(first['zeros_used'],14)
        self.assertGreater(first['mae_used'],first['mae_before'])
        self.assertFalse(report['consumer_proven'] or report['recovery_proven'])

    def test_scale_transfer(self):
        q,s,status = self.apply(Squeeze('transfer_only',64))
        self.assertIsNone(status)
        self.assertIs(q,self.q)
        self.assertTrue(torch.equal(self.s*64,s))
        record = measure(self.x,self.q,self.s,q,s,self.spans,Squeeze('transfer_only',64))
        for e in record['per_request']:
            self.assertEqual(e['code_changes'],0)
            self.assertEqual(e['merged_normal_pairs'],0)

    def test_dual_shared_modes(self):
        q,s,status = self.apply(Squeeze('shared_int8'))
        self.assertIsNone(status)
        self.assertTrue(torch.equal(s,torch.full_like(s,64.)))
        self.assertEqual(int(q.abs().max()),127)
        strong,ss,_ = self.apply(Squeeze('shared_7'))
        self.assertEqual(int(strong.abs().max()),7)
        qref,sref = activation_quant(self.x,self.s,'batch')
        self.assertTrue(torch.equal(qref,strong) and torch.equal(sref,ss))

    def test_skip_not_co_scheduled(self):
        for mode in ('shared_int8','shared_7'):
            q,s,reason = self.apply(Squeeze(mode),[Span('only',0,3)])
            self.assertEqual(reason,'NOT_CO_SCHEDULED')
            self.assertIs(q,self.q)
            self.assertIs(s,self.s)

    def test_padding_in_middle_and_tail(self):
        x = torch.cat([self.x,self.x[:1].clone()])
        q,s = pair(x)
        x[[1,3]] = math.nan
        spans = (Span('a',0,1),Span('b',2,3))
        for spec in (Squeeze('shared_7'),Squeeze('shared_int8'),Squeeze('transfer_only',64),
                     Squeeze('requant_scale',8),Squeeze('outlier',8)):
            z,t,_ = transform(x,q,s[:,None],spans,spec)
            self.assertTrue(torch.equal(z[[1,3]],q[[1,3]]))
            self.assertTrue(torch.equal(t[[1,3],0],s[[1,3]]))
            self.assertEqual(t.shape,(4,1))
            self.assertTrue(torch.isfinite(t).all())

    def test_mixed_and_reused_slots(self):
        g = torch.Generator().manual_seed(42)
        for width in (2048,4096):
            for step,size in enumerate((1,2,8,2,1)):
                x = torch.randn((2*size+1,width),generator=g).bfloat16()
                q,s = pair(x)
                spans = [Span(str((step,i)),2*i,2*i+2) for i in range(size)]
                z,t,reason = transform(x,q,s,spans,Squeeze('shared_int8'))
                if size == 1:
                    self.assertEqual(reason,'NOT_CO_SCHEDULED')
                else:
                    self.assertIsNone(reason)
                    self.assertTrue((t[:-1]==s[:-1].max()).all())
                    self.assertTrue(torch.equal(z[-1],q[-1]))

    def test_wrong_spans(self):
        for spans in [[],[Span('a',0,1),Span('a',1,2)],[Span('a',0,2),Span('b',1,2)],
                      [Span('a',-1,1)],[Span('a',0,0)],[Span('a',0,4)],[Span('a',True,2)]]:
            with self.assertRaises(ValueError):
                transform(self.x,self.q,self.s,spans,Squeeze('shared_int8'))

    def test_layout_and_inputs(self):
        spec=Squeeze('outlier',64)
        for x,q,s in [(self.x,self.q,self.s[0]),(self.x,self.q.int(),self.s),
                      (self.x,self.q,self.s.half()),(self.x,self.q,self.s*0),
                      (self.x,self.q,self.s.reshape(1,-1)),(self.x*math.inf,self.q,self.s),
                      (self.x[:,::2],self.q[:,::2],self.s)]:
            with self.assertRaises(ValueError): transform(x,q,s,self.spans,spec)

    def test_bad_modes(self):
        for k,v in [('other',1),('requant_scale',1),('outlier',True),('transfer_only',math.inf),
                    ('shared_7',64),('control',64),('requant_scale',math.nan),('outlier',300)]:
            with self.assertRaises(ValueError):Squeeze(k,v)


if __name__=='__main__':unittest.main()
