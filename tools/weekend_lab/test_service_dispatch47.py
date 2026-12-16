"""CPU counterexamples for two independent MoE mechanisms."""
from types import SimpleNamespace
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_dispatch_ops import (checked_dispatch, compare_selection,
                                                     overflow_weights, quantize_scores)


def inputs(ids=None, shared=False, mapping=None, first=0, size=None, spans=None):
    # Padding is dispatched too. Its weight must never be touched.
    logical=torch.tensor(ids if ids is not None else [[0,1],[2,1],[1,0],[0,3],[2,0]],
                         dtype=torch.int32)
    table=torch.tensor(mapping if mapping is not None else range(4),dtype=torch.int32)
    physical=table[logical]
    if shared:
        physical=torch.cat([physical,torch.full((len(logical),1),4,dtype=torch.int32)],1)
    groups=size or 4+int(shared)
    # Descending flat id within groups deliberately reverses schedule order.
    addresses=torch.full((physical.numel(),),-99,dtype=torch.int32)
    counts=[]
    pos=0
    for e in range(first,first+groups):
        at=[i for i,v in enumerate(physical.flatten().tolist()) if v==e]
        counts.append(len(at))
        for flat in reversed(at):
            addresses[flat]=-pos if pos%2 else pos
            pos+=1
    return dict(logical=logical,physical=physical,expanded=addresses,counts=torch.tensor(counts),
                spans=spans or [Span('a',0,1),Span('b',2,5)],experts=4,shared=int(shared),
                local_start=first,log2phy=table)


CAP=SimpleNamespace(mode='expert_overflow',gain=1)
SCORE=SimpleNamespace(mode='router_round',gain=3)


class Routing(unittest.TestCase):
    def test_real_order_shared_padding_and_non_target(self):
        args=inputs(shared=True)
        copies={k:x.clone() for k,x in args.items() if torch.is_tensor(x)}
        plan=checked_dispatch(**args)
        w=torch.tensor([[.75,.25,1],[.5,.5,1],[.5,.5,1],[.75,.25,1],[.25,.75,1]],
                       dtype=torch.bfloat16)
        before=w.clone()
        out,m=overflow_weights(plan,w,CAP)
        self.assertEqual((m['expert'],m['capacity'],m['assigned'],m['changed']),(0,2,4,2))
        self.assertEqual((m['last_kept'],m['first_omitted']),((3,0),(2,1)))
        expected=w.clone()
        expected[2,1]=expected[0,0]=0
        self.assertTrue(torch.equal(expected,out) and torch.equal(w,before))
        self.assertTrue(all(torch.equal(args[k],x) for k,x in copies.items()))
        # The other expert and shared branch on the same token remain, no renorm.
        y=torch.tensor([4.,8.,5.])
        self.assertEqual(float((w[0]*y).sum()),10.)
        self.assertEqual(float((out[0]*y).sum()),7.)

    def test_ep_evidence_is_bounded_and_commits_all_logical_rows(self):
        from fault_injection.b3.service_moe_call import DispatchProof
        a,b=DispatchProof(),DispatchProof()
        for start,proof in ((0,a),(2,b)):
            args=inputs(first=start,size=2,mapping=[2,1,0,3])
            plan=checked_dispatch(**args)
            ids=args['physical']
            w=((ids>=start)&(ids<start+2)).float()
            _,metrics=overflow_weights(plan,w,CAP)
            for _ in range(100):
                proof.record(dict(plan=plan,metrics=metrics),True)
            self.assertEqual(proof.snapshot()['eligible'],{'2':100})
            self.assertEqual(proof.owned,100 if start else 0)
            self.assertEqual(proof.changed,proof.owned)
            self.assertFalse(proof.first)
        self.assertEqual(a.snapshot()['order_sha256'],b.snapshot()['order_sha256'])
        self.assertIsNot(a.snapshot()['eligible'],a.eligible)
        invalid=dict(metrics,owned=False)
        with self.assertRaisesRegex(ValueError,'MOE_WRONG_OWNER'):
            b.record(dict(plan=plan,metrics=invalid),True)
        self.assertEqual(b.calls,100)
        with self.assertRaisesRegex(ValueError,'MOE_OWNERSHIP_DRIFT'):
            a.record(dict(plan=plan,metrics=metrics),True)

    def test_mapped_ep_and_nonlocal(self):
        kw=dict(shared=True,mapping=[2,1,0,3])
        for start,size in ((0,2),(2,3)):
            args=inputs(**kw,first=start,size=size)
            plan=checked_dispatch(**args)
            ids=args['physical']
            w=((ids>=start)&(ids<start+size)).float()
            out,m=overflow_weights(plan,w,CAP)
            self.assertEqual(m['physical'],2)
            if start:
                self.assertEqual(m['changed'],2)
                self.assertTrue(torch.equal(out[:,-1],w[:,-1]))
            else:
                self.assertIs(out,w)
                self.assertEqual(m['reason'],'NONLOCAL')
                with self.assertRaisesRegex(ValueError,'NONLOCAL_UNMASKED'):
                    overflow_weights(plan,torch.ones_like(w),CAP)

    def test_tie_boundary_and_zero(self):
        balanced=inputs([[0,1],[1,0],[2,3],[3,2],[0,1]])
        w=torch.ones(5,2)
        out,m=overflow_weights(checked_dispatch(**balanced),w,CAP)
        self.assertEqual(m['expert'],0)
        self.assertIs(out,w)
        self.assertEqual(m['reason'],'WITHIN_CAPACITY')
        out,m=overflow_weights(checked_dispatch(**inputs()),torch.zeros_like(w),CAP)
        self.assertEqual(m['reason'],'ALREADY_ZERO')
        self.assertEqual(m['changed'],0)

    def test_evidence_conflicts(self):
        for field,key,value in [('physical',(0,1),2),('counts',0,2),('expanded',0,0),
                                ('expanded',0,200),('logical',(0,1),0),('log2phy',0,2)]:
            args=inputs()
            args[field][key]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                checked_dispatch(**args)

    def test_changed_set_excludes_order_and_replica(self):
        ref=checked_dispatch(**inputs())
        ids=[[1,0],[2,3],[1,3],[0,3],[2,0]]
        new=checked_dispatch(**inputs(ids,mapping=[2,1,0,3]))
        self.assertEqual(compare_selection(ref,new),
                         dict(valid_rows=4,changed_sets=1,order_only=1,mapping_only=2))

    def test_both_single_and_multiple_valid_rows(self):
        scores=torch.tensor([[3.,.6,-.4],[float('nan'),2.,3.],[6.,.9,-2.],[0.,0.,0.]])
        spans=[Span('a',0,1),Span('b',2,4)]
        changed,m=quantize_scores(scores,spans,SCORE)
        self.assertEqual((m['valid_rows'],m['changed_rows']),(3,2))
        self.assertTrue(torch.isnan(changed[1,0]))
        self.assertEqual(changed[0].tolist(),[3.,1.,0.])
        self.assertEqual(changed[2].tolist(),[6.,0.,-2.])
        one,m=quantize_scores(scores[:1],spans[:1],SCORE)
        self.assertTrue(torch.equal(one,changed[:1]))
        self.assertNotEqual(scores[0].tolist(),one[0].tolist())
        with self.assertRaisesRegex(ValueError,'SCORE_NONFINITE'):
            quantize_scores(scores,[Span('a',0,4)],SCORE)
