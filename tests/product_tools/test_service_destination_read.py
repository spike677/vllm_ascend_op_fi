"""Exercise actual CPU tensor operations at both first-HC argument boundaries."""
import hashlib
import threading
from collections import Counter
from types import SimpleNamespace as NS
import unittest

import torch

from fault_injection.b3.quant_squeeze_join import SqueezeCounters
from fault_injection.b3.service_destination import Q4Destination, V41Destination
from fault_injection.b3.service_destination_read import ResidualRead


def fixture(q4=True):
    module=object()
    live=NS(model='q4' if q4 else 'v41',width=4,channels=2,heads=2,dim=2,
            spec=NS(mode='attention_residual',gain=1),steps=1,pending=None,module=module,
            thread=threading.get_ident(),measure=True,stats=SqueezeCounters(),first_failure=None,
            bound=lambda:True,examples={},trace=hashlib.sha256(),batches=Counter(),
            completed=0,padding=0,impl=NS(role=NS(has_long_context=False)))
    live.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',
                     token_row_ranges=dict(x=[0,2],y=[2,3]),request_ids=['x','y']),dict(x=2,y=1))
    live.path=ResidualRead(live)
    residual=torch.ones((3,8) if q4 else (3,2,4),dtype=torch.bfloat16)
    project=torch.full((3,4),-9.,dtype=torch.bfloat16)
    raw=torch.arange(12,dtype=torch.bfloat16).view(3,2,2)
    if q4:
        live.path.start(lambda:(residual,None,None))
    else:
        live.path.start(lambda x:x,residual)
    return live,residual,project,raw


def dispatch(live,raw,bad=False):
    ids=torch.tensor([0,1 if bad else 0,1])
    pos=torch.tensor([2,3,11])
    end=torch.tensor([4,12])
    meta=NS(num_actual_tokens=3)
    out=Q4Destination.attention(live,lambda *a:raw,live.module,raw,None,meta,raw,ids,pos,end)
    assert out is raw


class Delivery(unittest.TestCase):
    def test_qsa_before_gate_and_actual_combine(self):
        live,r,p,v=fixture()
        source=v.clone()
        dispatch(live,v)
        v.zero_()
        def combine_final(residual,proj):
            return residual+proj.repeat(1,2)
        def mix(arg,projection,inj):
            self.assertIs(projection,p)
            self.assertTrue(torch.equal(arg[:,:4],source.flatten(1)))
            self.assertTrue(torch.equal(arg[:,4:],r[:,4:]))
            return live.path.combine(combine_final,arg,projection),None,None
        result=live.path.reader(mix,r,p,None)
        self.assertTrue(torch.equal(result[0][:,:4],source.flatten(1)+p))
        self.assertEqual(live.stats.counts['hits'],1)
        self.assertEqual(live.path.routes,{'combine_final':1})
        self.assertEqual(live.stats.history[0]['metrics']['index'],0)
        self.assertTrue((r==1).all())
        self.assertIsNone(live.path.expected)
        self.assertIsNone(live.pending)

    def test_qsa_unknown_row_and_missing_consumer_do_not_count(self):
        for bad in (True,False):
            live,r,p,v=fixture()
            dispatch(live,v,bad)
            args=[]
            def bypass(a,b):
                args.append(a)
                return a.clone(),None,None
            live.path.reader(bypass,r,p)
            self.assertEqual(len(args),1)
            self.assertEqual(args[0] is r,bad)
            self.assertEqual(live.stats.counts['failed'],1)
            self.assertFalse(live.stats.counts['hits'])
            self.assertTrue((r==1).all())

    def test_v41_first_hc_only_and_same_token(self):
        lib=torch.library.Library('destination_review','FRAGMENT')
        lib.define('merge(Tensor x, Tensor r) -> Tensor')
        lib.impl('merge',lambda x,r:r+x.unsqueeze(-2),'CPU')
        live,r,p,v=fixture(False)
        live.post_op=torch.ops.destination_review.merge.default
        src=v.clone()
        swa=NS(num_actual_tokens=3,num_reqs=2,query_start_loc=torch.tensor([0,2,3]),
               positions=torch.tensor([1,2,6]),seq_lens=torch.tensor([3,7]))
        V41Destination.attention(live,lambda *a:v,live.module,v,NS(swa=swa),None)
        v.neg_()
        def post(x,residual):
            return live.post_op(x.unsqueeze(0),residual.unsqueeze(0)).squeeze(0)
        out=live.path.reader(post,p,r)
        self.assertTrue(torch.equal(out[:,0],src.flatten(1)+p))
        self.assertTrue(torch.equal(out[:,1],r[:,1]+p))
        self.assertEqual(live.stats.counts['hits'],1)
        self.assertEqual(live.stats.history[0]['metrics']['index'],1)
        live.path.start(lambda x:x,r)
        self.assertTrue(torch.equal(live.path.reader(post,p,r),post(p,r)))
        self.assertEqual(live.stats.counts['attempts'],1)
        self.assertIsNone(live.pending)

    def test_swapped_residual_and_duplicate_are_refused_before_substitution(self):
        for duplicate in (True,False):
            live,r,p,v=fixture()
            dispatch(live,v)
            actual=r if duplicate else r.clone()
            if duplicate:
                dispatch(live,v)
            got=live.path.reader(lambda a,b:a,actual,p)
            self.assertIs(got,actual)
            self.assertIsNone(live.pending)
            self.assertEqual(live.stats.counts['failed'],1)
            self.assertEqual(live.stats.counts['hits'],0)
