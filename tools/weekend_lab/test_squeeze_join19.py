"""Synthetic QMM calls only. No device claims."""
import unittest
from types import SimpleNamespace

import torch

from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_join import local_spans, invoke_qmm, SqueezeCounters


class Consumer(unittest.TestCase):
    def setUp(self):
        self.m = SimpleNamespace(weight=torch.eye(4,dtype=torch.int8),weight_scale=torch.ones(4))
        self.x = torch.tensor([[1.,-15.,-3.,127.],[-4.,-8.,5.,127.],[1.,400.,512.,-256.]])
        self.s = self.x.abs().amax(1)/127
        self.q = torch.round(self.x/self.s[:,None]).to(torch.int8)
        self.fact = dict(status='OBSERVED',token_row_status='OBSERVED', request_ids=['b','a'],
                         token_row_ranges={'a':[2,3],'b':[0,2]})
        self.rows = local_spans(self.fact, {'a':1,'b':2},3)
        self.stats = SqueezeCounters()
        self.calls = 0

    def native(self,x1,x2,scale,*,pertoken_scale):
        self.calls += 1
        self.q_used = x1
        self.s_used = pertoken_scale
        return (x1.float() * pertoken_scale[:,None]) @ (x2.float()*scale)

    def call(self, name='shared_int8', factor=1, *, args=None, kwargs=None, base=None, **change):
        data=dict(module=self.m,source=self.x,produced=(self.q,self.s[:,None]),
                  spans=self.rows,spec=Squeeze(name,factor),stats=self.stats)
        data.update(change)
        return invoke_qmm(base or self.native,(self.q,self.m.weight,self.m.weight_scale) if args is None else args,
            {'pertoken_scale':self.s} if kwargs is None else kwargs,**data)

    def test_pair_consumed_by_exact_projection(self):
        result = self.call(sample=True)
        self.assertTrue(torch.equal(result,torch.round(self.x/(512/127))*(512/127)))
        self.assertIsNot(self.q,self.q_used)
        self.assertEqual(self.stats.counts['hits'],1)
        self.assertEqual(self.stats.history[-1]['changed_requests'],1)
        self.assertEqual(self.calls,1)

    def test_keywords_and_unchanged_integer(self):
        kw=dict(x1=self.q,x2=self.m.weight,scale=self.m.weight_scale,pertoken_scale=self.s)
        self.call('transfer_only',64,args=(),kwargs=kw)
        self.assertIs(self.q,self.q_used)
        self.assertIs(self.s,kw['pertoken_scale'])
        self.assertTrue(torch.equal(self.s_used,self.s*64))

    def test_refuse_unproven_join(self):
        for params in [dict(produced=(self.q.clone(),self.s)),dict(produced=(self.q,self.s.clone())),
                       dict(kwargs=dict(pertoken_scale=self.s,group_sizes=[1])),
                       dict(kwargs=dict(pertoken_scale=self.s,x1=self.q)),
                       dict(args=(self.q,self.m.weight.clone(),self.m.weight_scale))]:
            with self.assertRaises(ValueError):self.call(**params)
        self.assertEqual(self.calls,0)
        self.assertEqual(self.stats.first_error,'D032_PAIR')
        self.assertEqual(self.stats.counts['failed'],5)

    def test_schedule(self):
        self.assertEqual([r.sequence for r in self.rows],['b','a'])
        for change,counts in [({},dict(a=1)),({},dict(a=2,b=1)),({'status':'UNKNOWN'},dict(a=1,b=2)),
                             ({'token_row_status':'UNKNOWN'},dict(a=1,b=2))]:
            with self.assertRaises(ValueError):local_spans(self.fact|change,counts,3)

    def test_repeated_batches_and_skips(self):
        for i in range(80):
            self.call(spans=self.rows if i%2 else self.rows[:1])
        self.assertEqual(self.stats.counts['hits'],40)
        self.assertEqual(self.stats.skipped['NOT_CO_SCHEDULED'],40)
        self.assertEqual(self.calls,80)
        self.assertEqual(len(self.stats.history),4)

    def test_no_replay(self):
        def fail(*args,**kwargs):
            self.calls+=1
            raise RuntimeError('internal')
        with self.assertRaises(RuntimeError):self.call(base=fail)
        self.assertEqual(self.calls,1)
        self.assertEqual(self.stats.counts['consumed'],0)
        self.assertEqual(self.stats.counts['hits'],0)

    def test_no_change(self):
        out=self.call('control')
        self.assertTrue(torch.equal(out,self.q.float()*self.s[:,None]))
        self.assertEqual(self.stats.counts['hits'],0)
        self.assertEqual(self.stats.skipped['CONTROL'],1)


if __name__=='__main__':unittest.main()
