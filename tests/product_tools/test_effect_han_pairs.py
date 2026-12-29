"""Whole Han glyphs and bounded continuation on the actual sampler adapters."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import torch

from dcatpfi_tools.effect_distribution import Distribution, NAMES, Row, RARE, ANCHORS
from dcatpfi_tools.effect_sampling import Sampling
from test_effect_sampling import V1, V2, W, scores
from test_effect_linear import Linear


class Pieces:
    all_special_ids=[11]
    # Emulate context-dependent encoding with a common two-token prefix.
    def __init__(self):
        self.tokens=dict(zip(sorted(RARE)[:2],[(4,8),(4,9)]))
    def get_vocab(self):
        return {str(i):i for i in range(W)}
    def encode(self,text,**kw):
        for i,s in enumerate(ANCHORS):
            if text.startswith(s):
                return [W+i]+(list(self.tokens[text[len(s):]]) if text!=s else [])
        return [0,0]
    def decode(self,ids,**kw):
        if ids[0]<W:
            return 'x'
        return ANCHORS[ids[0]-W]+next((k for k,v in self.tokens.items() if v==tuple(ids[1:])),'')


class HanPairs(unittest.TestCase):
    def setUp(self):
        self.d=Distribution('MRv2',NAMES[2],'high',Pieces(),W,[7])
        self.d.rare_rate=100

    def test_automatic_and_special(self):
        self.assertEqual(self.d.pairs,{4:[8,9]})
        self.assertEqual((self.d.pool['single'],self.d.pool['double']),(0,2))
        t=Pieces()
        t.all_special_ids=[8]
        self.assertEqual(Distribution('MRv2',NAMES[2],'low',t,W,()).pairs,{4:[9]})
        t.all_special_ids=[4]
        with self.assertRaisesRegex(ValueError,'NO_RARE'):
            Distribution('MRv2',NAMES[2],'low',t,W,())
        t=Pieces()
        enc=t.encode
        t.encode=lambda s,**kw:enc(s)+([2] if s.startswith(ANCHORS[-1]) and s!=ANCHORS[-1] else [])
        with self.assertRaisesRegex(ValueError,'NO_RARE'):
            Distribution('MRv2',NAMES[2],'high',t,W,())

    def test_budget_masks_controls_cooling(self):
        row=Row('a',3,42,(),remaining=2)
        src=scores(1)
        for bad in (replace(row,remaining=None),replace(row,remaining=1),replace(row,reserved=(4,)),
                    replace(row,reserved=(8,9)),replace(row,can_score=False),replace(row,tail=(4,))):
            self.assertEqual(self.d.apply(src,[bad])[1],0)
        follow=replace(row,follow=4,remaining=1,tail=(4,))
        self.d.rare_rate=0
        self.assertEqual(self.d.apply(src,[follow])[2],2)
        y=self.d.apply(src,[replace(follow,reserved=(8,))])[0]
        self.assertEqual(torch.where(y!=src)[1].tolist(),[9])
        for bad in (replace(follow,tail=(9,8,4)),replace(follow,remaining=0),
                    replace(follow,tail=(1,)),replace(follow,follow=None)):
            self.assertEqual(self.d.apply(src,[bad])[1],0)
        src[0,8:10]=-torch.inf
        self.d.rare_rate=100
        self.assertEqual(self.d.apply(src,[row])[1],0)
        self.assertEqual(self.d.apply(src,[follow])[1],0)
        src[0,8:10]=0.
        src[0,7]=4.
        self.assertEqual(self.d.apply(src,[follow])[1],0)

    def test_conditional_never_uses_an_organic_start(self):
        a=Row('a',3,42,(),remaining=3)
        b=replace(a,position=4,tail=(4,),proposed=True)
        src=scores(2)
        y=self.d.apply(src,[a,b])[0]
        self.assertEqual(torch.where(y!=src)[1].tolist(),[4,8,9])
        self.assertTrue(torch.equal(src,scores(2)))
        for first,second in [(a,replace(b,position=5)),(a,replace(b,request='b')),
                             (replace(a,reserved=(4,)),b),(a,replace(b,proposed=False))]:
            self.assertTrue(self.d.apply(src,[first,second])[0][1].equal(src[1]))
        src[0,4]=-torch.inf
        self.assertTrue(self.d.apply(src,[a,b])[0].equal(src))

    def hook(self,r):
        h=Sampling(r,Pieces(),W,[7],42,NAMES[2],'high',spec=getattr(r,'spec',None))
        h.attach()
        self.addCleanup(lambda: h.detach() if h.hooks else None)
        h.algorithm.rare_rate=100
        if h.target:
            state=r.sampler.req_states
            state.all_token_ids.gpu=torch.nn.functional.pad(state.all_token_ids.gpu,(0,30))
            for slot in (2,0):
                r.sampler.add_request(slot,NS(max_tokens=12))
        return h

    def test_native_return_and_next_real_input(self):
        for case in ('match','mismatch','reregister','jump','miss','stop'):
            r=V2()
            h=self.hook(r)
            x=scores(2)
            if case=='miss':
                x[0,4]=-120.
            y=r.sample(x,r.batch).tolist()
            self.assertEqual(y[0],0 if case=='miss' else 4)
            self.assertEqual(2 in h.follow,case!='miss')
            h.algorithm.rare_rate=0
            if case=='reregister':
                r.sampler.add_request(2,NS(max_tokens=12))
            if case=='stop':
                h.detach()
                self.assertFalse(h.follow)
                continue
            state=r.sampler.req_states
            state.all_token_ids.gpu[2,5:7]=3 if case=='mismatch' else 4
            state.total_len.gpu[2]=7 if case=='jump' else 6
            r.batch.p[0]=int(state.total_len.gpu[2])-1
            r.batch.local.reverse()
            r.batch.req_ids.reverse()
            r.batch.idx_mapping_np.reverse()
            r.batch.p.reverse()
            z=r.sample(scores(2),r.batch).tolist()
            self.assertIsNone(h.reason)
            self.assertEqual(z[1] in (8,9),case=='match')
            self.assertFalse(h.follow)

    def test_draft_rejected_never_advances(self):
        for method in ('mtp','eagle3','dflash'):
            for accepted in (0,1):
                r=Linear(method,1,1,accepted)
                h=self.hook(r)
                base=scores(3)
                old=r.raw_drafts.clone()
                r.sample(base,r.batch)
                self.assertIsNone(h.reason)
                expected=scores(3)
                expected[2,6]=-torch.inf  # native unchanged ordinary request masks column six
                self.assertTrue(old.equal(r.raw_drafts) and base.equal(expected))
                self.assertEqual(h.counts['accepted_drafts'],accepted)
                self.assertEqual(h.counts['unreturned_changed'],1-accepted)
                self.assertEqual(h.counts['verified_prefix_changed'],1+accepted)
                self.assertFalse(h.follow) # the fixture returns a correction or bonus ID 2

    def test_v1_history_and_lifetime(self):
        for reused in (False,True):
            r=V1()
            r.input_batch.req_output_token_ids[0]=[3]
            r.requests['a'].sampling_params.max_tokens=12
            h=self.hook(r)
            self.assertEqual(r._sample(scores())[0].item(),4)
            r.input_batch.req_output_token_ids[0].append(4)
            h.algorithm.rare_rate=0
            if reused:
                r.requests['a']=NS(sampling_params=NS(seed=44,max_tokens=12))
            self.assertEqual(r._sample(scores())[0].item() in (8,9),not reused)
            self.assertIsNone(h.reason)

class Mixed(Pieces):
    def __init__(self):
        super().__init__()
        self.tokens.update(zip(sorted(RARE)[2:5],[(1,),(2,),(3,)]))
        self.model=NS(decode_single_token_bytes=self.piece)

    def piece(self,t):
        return {0:b'x',4:b'\xe5\x98',5:b'\xe8\x9b',8:b'\x8a',9:b'\xa0'}.get(t,b'y')

class HanPriority(unittest.TestCase):
    def test_single_first_licensed_supplement_and_no_fragment(self):
        a=Distribution('MRv2',NAMES[2],'high',Mixed(),W,[7])
        a.rare_rate=100
        r=Row('one',3,11,(),remaining=3)
        def changed(**kw):
            x=scores(1)
            return torch.where(a.apply(x,[replace(r,**kw)])[0]!=x)[1].tolist()
        self.assertEqual(changed(),[1,2,3])
        self.assertEqual(changed(tail=(1,)),[2,3])
        self.assertEqual(changed(tail=(1,2)),[4])
        self.assertEqual(changed(tail=(1,2),remaining=1),[3])
        self.assertEqual(changed(tail=(1,2,4,8)),[3])
        self.assertEqual(changed(tail=(1,2,4,8,5)),[])
        self.assertEqual(changed(tail=(1,2,5),retry=True),[])
        self.assertEqual(changed(tail=(5,8)),[1,2,3])
        self.assertEqual(changed(tail=(4,)),[])
        self.assertEqual(changed(tail=(4,),follow=4),[8,9])
        self.assertEqual(changed(tail=(1,2),reserved=(8,9)),[])
        self.assertEqual(changed(tail=(1,2),retry=True),[3])
        self.assertEqual(changed(tail=(1,2),retry=True,remaining=0),[])
        self.assertEqual(changed(tail=(1,2),retry=True,reserved=(3,)),[])
        self.assertEqual(changed(tail=(1,2),retry=True,can_score=False),[])

    def test_one_retry_after_miss_only_same_owner_and_actual_history(self):
        for case in ('retry','new','stop','jump','fragment','changed','twice'):
            r=V2()
            h=Sampling(r,Mixed(),W,[7],42,NAMES[2],'high')
            h.attach()
            try:
                h.algorithm.rare_rate=100
                state=r.sampler.req_states
                state.all_token_ids.gpu=torch.nn.functional.pad(state.all_token_ids.gpu,(0,16))
                state.all_token_ids.gpu[2,2:5]=0
                for slot in (2,0):
                    r.sampler.add_request(slot,NS(max_tokens=15))
                x=scores(2)
                chosen={'fragment':5,'stop':7}.get(case,0)
                x[0,chosen]=62.
                self.assertEqual(r.sample(x,r.batch).tolist()[0],chosen)
                self.assertEqual(2 in h.follow,case!='stop')
                h.algorithm.rare_rate=0
                if case=='new':
                    r.sampler.add_request(2,NS(max_tokens=15))
                state.all_token_ids.gpu[2,5]=9 if case=='changed' else chosen
                state.total_len.gpu[2]=7 if case=='jump' else 6
                r.batch.p[0]=int(state.total_len.gpu[2])-1
                raw=scores(2)
                if case=='twice':
                    raw[0,0]=62.
                y=r.sample(raw,r.batch).tolist()
                self.assertIsNone(h.reason)
                self.assertEqual(y[0]!=0,case=='retry')
                self.assertFalse(2 in h.follow)
                self.assertEqual(h.counts['han_retry_changed'],int(case in ('retry','twice')))
                self.assertEqual(h.counts['han_retry_sampled'],int(case=='retry'))
            finally:
                h.detach()
                self.assertFalse(h.follow)

    def test_mtp_and_dflash_retained_rows_only(self):
        for method,capacity in [('mtp',1),('dflash',5)]:
            for accept in (0,1):
                r=Linear(method,capacity,1,accept)
                h=Sampling(r,Mixed(),W,[7],42,NAMES[2],'high',spec=r.spec)
                h.attach()
                try:
                    h.algorithm.rare_rate=100
                    state=r.sampler.req_states
                    state.all_token_ids.gpu=torch.nn.functional.pad(state.all_token_ids.gpu,(0,20))
                    for slot in (2,0):
                        r.sampler.add_request(slot,NS(max_tokens=15))
                    # Offer a pair after retained singles. The fixture's actual
                    # return is [2] or [4,2], never the proposed suffix.
                    x=scores(3)
                    raw_drafts=r.raw_drafts.clone()
                    r.sample(x,r.batch)
                    self.assertIsNone(h.reason)
                    self.assertEqual(h.counts['unreturned_changed'],1-accept)
                    self.assertEqual(h.counts['han_prefix_sampled'],accept)
                    self.assertEqual(h.counts['han_suffix_sampled'],0)
                    self.assertTrue(torch.equal(raw_drafts,r.raw_drafts))
                    self.assertNotIn(2,h.follow)
                    # No start on an unowned split byte inside the draft.
                    if not accept:
                        r.drafts[1]=5
                        r.sample(scores(3),r.batch)
                        self.assertEqual(h.counts['unreturned_changed'],1)
                finally:
                    h.detach()

    def test_retry_is_from_retained_prefix_only_across_draft_lengths(self):
        for method,steps in [('mtp',1),('dflash',5)]:
            for accepted in range(steps+1):
                r=Linear(method,steps,steps,accepted)
                tok=Mixed()
                tok.tokens={k:v for k,v in tok.tokens.items() if v not in ((2,),(3,))}
                h=Sampling(r,tok,W,[7],42,NAMES[2],'high',spec=r.spec)
                h.attach()
                try:
                    h.algorithm.rare_rate=100
                    state=r.sampler.req_states
                    state.all_token_ids.gpu=torch.nn.functional.pad(state.all_token_ids.gpu,(0,30))
                    for slot in (2,0):
                        r.sampler.add_request(slot,NS(max_tokens=20))
                    # The only eligible single ID is 1. The native test fixture
                    # returns zero or more natural 4s, then a correction/bonus 2.
                    r.sample(scores(steps+2),r.batch)
                    self.assertIsNone(h.reason)
                    self.assertEqual(h.counts['accepted_drafts'],accepted)
                    self.assertEqual(h.counts['han_prefix_sampled'],0)
                    self.assertEqual(h.counts['han_suffix_sampled'],0)
                    # 4 is a natural unclaimed start. A draft that was
                    # rejected must not cancel or advance a real miss.
                    self.assertEqual(2 in h.follow,not accepted)
                    row=Row('a',5+accepted,42,(3,2,3)+(4,)*accepted+(2,),remaining=5)
                    state_row=h.resume_pair(2,h.stop_slots[2],row)
                    self.assertEqual(state_row.retry,not accepted)
                    self.assertIsNone(state_row.follow)
                finally:
                    h.detach()
                    self.assertFalse(h.follow)
