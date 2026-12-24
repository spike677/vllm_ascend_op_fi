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
