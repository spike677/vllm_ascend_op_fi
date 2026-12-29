"""Short deterministic effect checks with real torch tensors and no server."""
import json
import os
import sys
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from dcatpfi_tools.effect_distribution import Distribution, LEVELS, NAMES, Row
from dcatpfi_tools.effect_sampling import Sampling
from dcatpfi_tools.effect_worker import EffectWorker, PROTOCOL

W = 12


def encoded_context(table,text):
    # Mock tokenizer has six encoded prompts outside its tiny output range.
    from dcatpfi_tools.effect_distribution import ANCHORS
    for i,s in enumerate(ANCHORS):
        if text.startswith(s):
            return [len(table)+i]+([table.index(text[len(s):])] if text!=s else [])
    return [table.index(text)] if text in table else [3,4]


def decoded_context(table,ids):
    from dcatpfi_tools.effect_distribution import ANCHORS
    return ''.join(table[i] if i<len(table) else ANCHORS[i-len(table)] for i in ids)


class Tokenizer:
    all_special_ids = [11]
    pad_token_id = 10
    glyphs = '01234567龘爨xy'

    def get_vocab(self):
        return {s:i for i,s in enumerate(self.glyphs)}

    def encode(self, text, **_):
        return encoded_context(self.glyphs,text)

    def decode(self, ids, **_):
        return decoded_context(self.glyphs,ids)


def register(r):
    for slot in r.batch.idx_mapping_np:
        r.sampler.add_request(slot,NS(stop_token_ids=[]))


def scores(n=2):
    v = torch.zeros(n,W)
    v[:,0] = 1.
    v[:,5] = -torch.inf
    return v


def hook(r, name=NAMES[0], level='high'):
    return Sampling(r,Tokenizer(),W,(7,),13,name,level)


class V1Sampler:
    calls = 0
    def __call__(self, logits, sampling_metadata):
        self.raw = logits.log_softmax(dim=-1)
        copy = logits.clone()
        copy[:,6] = -torch.inf  # existing native constraint
        return self.sample(copy, sampling_metadata)

    def sample(self, logits, sampling_metadata):
        self.seen = logits
        self.calls += 1
        return logits.argmax(-1)


class V1:
    def __init__(self):
        self.sampler = V1Sampler()
        self.requests = {'a':NS(sampling_params=NS(seed=44)), 'b':NS(sampling_params=NS())}
        self.num_discarded_requests = 0
        self.discard_request_indices = NS(np=[1])
        self.input_batch = NS(req_ids=['a','b'], req_output_token_ids=[[4],[2]],
                              sampling_metadata=NS(output_token_ids=[]))

    def _sample(self,logits,spec_decode_metadata=None):
        return self.sampler(logits[:2], self.input_batch.sampling_metadata)


class V2Sampler:
    num_speculative_tokens = 1  # MRv2 passes decode_query_len
    calls = 0
    def __init__(self):
        self.req_states = NS(
            req_id_to_index={'a':2,'b':0}, index_to_req_id={0:'b',2:'a'},
            prompt_len=NS(gpu=torch.tensor([2,1,2])),
            prefill_len=NS(gpu=torch.tensor([2,1,3])),
            total_len=NS(gpu=torch.tensor([3,1,5])),
            all_token_ids=NS(gpu=torch.tensor([[1,2,4,9,9,8],[9]*6,[9,9,3,2,3,9]])))

    def add_request(self, req_idx, sampling_params):
        self.last_added=(req_idx,sampling_params)

    def sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np,
               pos, input_ids, expanded_local_pos, seq_lens_upper_bound_np,
               return_logprobs=False):
        self.calls += 1
        processed=self.apply_sampling_params(logits,expanded_idx_mapping,idx_mapping,idx_mapping_np,
                                              pos,input_ids,expanded_local_pos,seq_lens_upper_bound_np)
        return processed.argmax(-1)

    def apply_sampling_params(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np,
                              pos, input_ids, expanded_local_pos, seq_lens_upper_bound_np):
        self.seen=logits.clone()
        logits[:,6]=-torch.inf
        return logits


class Returned(tuple):
    def tolist(self):
        return self[0].sampled_token_ids[:,0].tolist()


class V2:
    def __init__(self):
        self.sampler = V2Sampler()
        self.batch = NS(req_ids=['a','b'],idx_mapping_np=[2,0],num_draft_tokens=0,
                        local=[2,0],p=[4,2])

    def sample(self,hidden_states,input_batch,grammar_output=None):
        slots = torch.tensor(input_batch.local)
        self.raw = hidden_states.clone()
        result = self.sampler.sample(hidden_states,slots,slots,input_batch.local,
            torch.tensor(input_batch.p),slots*0,slots*0,None)
        self.after = hidden_states
        input_batch.cu_num_logits_np=list(range(len(slots)+1))
        counts=torch.tensor(input_batch.p)+1>=self.sampler.req_states.prefill_len.gpu[slots]
        return Returned((NS(sampled_token_ids=result[:,None]),counts.long(),torch.zeros_like(slots)))


class TestDistribution(unittest.TestCase):
    def test_budget_and_exclusions(self):
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            for kind,levels in LEVELS.items():
                for name in NAMES:
                    for level,(_,normal_budget) in levels.items():
                        bound = normal_budget * (2 if name==NAMES[2] else 1)
                        d = Distribution(kind,name,level,Tokenizer(),W,(7,))
                        x = scores(6).to(dtype)
                        x[:,7]=-30.
                        x[1,4]=torch.nan
                        x[2,5]=torch.inf
                        x[3,:]=-torch.inf
                        x[4,1:]=-torch.inf
                        before=x.clone()
                        rows=[Row('abc',1,4,(4,))]*5+[None]
                        out,count,changed=d.apply(x,rows)
                        self.assertEqual(count,1)
                        self.assertGreater(changed,0)
                        torch.testing.assert_close(x,before,equal_nan=True)
                        torch.testing.assert_close(out[1:],before[1:],equal_nan=True)
                        self.assertTrue(torch.equal(out[0,[5,7,10,11]],x[0,[5,7,10,11]]))
                        diff=(out[0]!=x[0]).nonzero().flatten()
                        self.assertLessEqual((out[0,diff]-x[0,diff]).abs().max(),bound)
                        if name==NAMES[2]:
                            self.assertEqual(diff.tolist(),[8,9])
                        if name==NAMES[0]:
                            self.assertEqual(diff.tolist(),[4])

    def test_tp_matching_no_rng_or_rank(self):
        rows=[Row('a',9,44,()),Row('b',9,44,())]
        d=Distribution('MRv2',NAMES[1],'high',Tokenizer(),W,())
        old=torch.random.get_rng_state()
        a,_,_=d.apply(scores(),rows)
        b,_,_=d.apply(scores(),rows[::-1])
        self.assertTrue(torch.equal(a,b.flip(0)))
        self.assertFalse(torch.equal(a[0],a[1]))
        self.assertTrue(torch.equal(old,torch.random.get_rng_state()))

    def test_rare_bias_never_forces_a_winner(self):
        for kind in LEVELS:
            d=Distribution(kind,NAMES[2],'high',Tokenizer(),W,())
            x=scores()
            x[0,8:10]=-80.
            x[1,8:10]=-torch.inf
            y,count,words=d.apply(x,[Row('a',4,0,(2,)),Row('b',3,0,())])
            self.assertEqual((count,words),(1,2))
            self.assertTrue(torch.equal(x.argmax(-1),y.argmax(-1)))
            self.assertTrue(torch.equal(x[1],y[1]))
            self.assertTrue(bool((y[0,8:10]>x[0,8:10]).all()))

    def test_rare_cooldown_frequency_and_diversity(self):
        from dcatpfi_tools.effect_han_data import COMPLEX_HAN as THIRD
        tok=Tokenizer()
        tok.glyphs='0123456789xy'+''.join(sorted(THIRD)[:137])
        n=len(tok.glyphs)
        d=Distribution('MRv2',NAMES[2],'high',tok,n,())
        history=tuple(range(12,24))
        tok.decode=lambda *a,**k:self.fail('decode after prepare')
        rows=[Row('one',p,42,history) for p in range(500)]
        raw=torch.zeros(len(rows),n)
        raw[:,34]=-torch.inf
        result,hits,count=d.apply(raw,rows)
        self.assertTrue(150<=hits<=200)
        self.assertTrue(hits*11<=count<=hits*12)
        self.assertTrue(torch.equal(result[:,:24],raw[:,:24]))
        self.assertTrue((result[:,34]==-torch.inf).all())
        self.assertGreater(result[0:50].unique().numel(),20)
        self.assertTrue(torch.equal(result,d.apply(raw,rows[::-1])[0].flip(0)))
        tiny=Distribution('MRv1',NAMES[2],'high',Tokenizer(),W,())
        self.assertEqual(tiny.apply(scores(1),[Row('a',4,0,(8,9))])[1:],(0,0))

    def test_degrade_keeps_tail_masks_specials_and_can_miss(self):
        d=Distribution('MRv1',NAMES[3],'high',Tokenizer(),W,(7,))
        rows=[Row('one',p,42,()) for p in range(60)]
        raw=scores(len(rows))
        raw[:,:5]=torch.tensor([5.,4.,3.,2.,1.])
        raw[:,10:]=100.
        out,hits,count=d.apply(raw,rows)
        self.assertTrue(0<hits<len(rows) and hits<=count<=4*hits)
        self.assertTrue(torch.equal(raw[:,4:],out[:,4:]))
        self.assertTrue((out[:,:4]>=1.).all())
        self.assertTrue(torch.isfinite(raw).equal(torch.isfinite(out)))
        self.assertTrue((raw[:,0]>out[:,0]).any())
        raw[:,0]=200.
        out,_,_=d.apply(raw,rows)
        self.assertTrue(raw.argmax(1).equal(out.argmax(1)))

    def test_pool_filters_cache_and_bounded_work(self):
        from dcatpfi_tools.effect_han_data import COMPLEX_HAN as THIRD,SECOND
        tok=Tokenizer()
        tok.glyphs='0123456789xy國學時魅一'+''.join(sorted(THIRD)[:100])+''.join(sorted(SECOND-THIRD)[:30])
        n=len(tok.glyphs)
        cache={}
        d=Distribution('MRv2',NAMES[2],'high',tok,n,(),cache)
        self.assertEqual(len(d.rare),100)
        self.assertFalse(set(d.rare.values()) & set('國學時魅一'))
        self.assertEqual(d.pool['screened'],2810)
        self.assertEqual(d.pool['single'],100)
        original=tok.decode
        tok.decode=lambda *a,**kw:self.fail('pool recomputed')
        other=Distribution('MRv2',NAMES[2],'high',tok,n,(),cache)
        self.assertTrue(other.pool['cache_hit'])
        self.assertEqual(other.pool_ids,d.pool_ids)
        tok.decode=original
        tok.glyphs=tok.glyphs[:-85]
        other=Distribution('MRv2',NAMES[2],'high',tok,n,(),cache)
        self.assertFalse(other.pool['cache_hit'])
        self.assertNotEqual(other.pool_ids,d.pool_ids)
        d.rare_rate=100
        row=Row('check',7,42,tuple(range(12)))
        src=torch.zeros(1,n)
        src[0,0]=1
        a,_,count=d.apply(src,[row])
        self.assertEqual(count,12)
        self.assertTrue(torch.equal(a,d.apply(src,[row])[0]))

    def test_empty_and_rare(self):
        tok=Tokenizer()
        tok.encode=lambda *a,**k:[1,2]
        with self.assertRaisesRegex(ValueError,'NO_RARE'):
            Distribution('MRv1',NAMES[2],'low',tok,W,())
        d=Distribution('MRv1',NAMES[0],'high',tok,W,())
        self.assertEqual(d.apply(scores(),[Row('a',0,1,()),None])[1:],(0,0))
        with self.assertRaisesRegex(ValueError,'FULL_LOGITS'):
            d.apply(scores()[:,:6],[None,None])


class TestSamplers(unittest.TestCase):
    def test_long_async_and_reassigned_history(self):
        from dcatpfi_tools.effect_sampling import _v1,_v2
        r=V1()
        b=r.input_batch
        b.prev_req_id_to_index={'a':1,'b':0}
        prev={}
        for n in range(16):
            b.req_output_token_ids=[[-1]*(n+1),[-1]]
            b.prev_sampled_token_ids=torch.tensor([[40],[n]])
            a,_=_v1(r,b.sampling_metadata,prev,42)
        self.assertEqual(a.tail,tuple(range(4,16)))
        r.requests['a']=NS()
        b.req_output_token_ids=[[-1]*17,[]]
        b.prev_sampled_token_ids[1,0]=77
        self.assertEqual(_v1(r,b.sampling_metadata,prev,42)[0].tail,(77,))
        r=V2()
        s=r.sampler.req_states
        s.all_token_ids.gpu=torch.arange(60).reshape(3,20)
        s.total_len.gpu[2]=18
        ix=torch.tensor([0,2])
        args=dict(idx_mapping_np=[0,2],idx_mapping=ix,expanded_idx_mapping=ix,
                  expanded_local_pos=ix*0,pos=torch.tensor([2,17]))
        b,a=_v2(r.sampler,r.batch,args,42)
        self.assertEqual(a.tail,tuple(range(46,58)))
        self.assertEqual(b.tail,(2,))
        s.index_to_req_id[2]='other'
        with self.assertRaisesRegex(ValueError,'OWNER'):
            _v2(r.sampler,r.batch,args,42)

    def test_async_reorder_reset(self):
        r=V1()
        s=r.sampler
        original=s.sample
        h=hook(r)
        h.attach()
        b=r.input_batch
        b.prev_req_id_to_index={'a':1,'b':0}
        for i,t in enumerate((3,2,3)):
            b.req_output_token_ids=[[-1]*(i+1),[-1]]
            b.prev_sampled_token_ids=torch.tensor([[4],[t]])
            out=r._sample(scores(4))
        self.assertEqual(out.tolist(),[2,4])
        self.assertEqual(s.calls,3)
        self.assertEqual(h.tail['a'][2],(3,2,3))
        self.assertTrue(torch.equal(s.raw,scores().log_softmax(-1)))
        self.assertTrue(s.seen[:,6].isneginf().all())
        r.requests['a']=NS(sampling_params=NS())
        b.req_output_token_ids=[[-1]*4,[-1]]
        b.prev_sampled_token_ids=torch.tensor([[4],[2]])
        r.num_discarded_requests=1
        self.assertEqual(r._sample(scores()).tolist(),[2,0])
        self.assertEqual(h.tail['a'][2],(2,))
        b.prev_req_id_to_index={}
        self.assertEqual(r._sample(scores()).tolist(),[0,0])
        h.detach()
        self.assertIs(r.sampler,s)
        self.assertEqual(s.sample,original)
        self.assertFalse(h.tail)
        self.assertNotIn('_sample',vars(r))
        self.assertNotIn('sample',vars(s))

    def test_v2_shard_history_and_no_prompt(self):
        r=V2()
        h=hook(r)
        h.attach()
        register(r)
        self.assertEqual(r.sample(scores(),r.batch).tolist(),[2,4])
        self.assertTrue(torch.equal(r.after,r.raw))
        r.batch.local,r.batch.p=[0],[2]
        r.batch.req_ids,r.batch.idx_mapping_np=['b'],[0]
        self.assertEqual(r.sample(scores(1),r.batch).tolist(),[4])
        state=r.sampler.req_states
        state.prompt_len.gpu[0]=3
        state.prefill_len.gpu[0]=3
        self.assertEqual(r.sample(scores(1),r.batch).tolist(),[0])
        r.batch.p=[1]
        self.assertEqual(r.sample(scores(1),r.batch).tolist(),[0])
        self.assertEqual(h.counts['skipped'],1)
        self.assertEqual(h.counts['changed'],3)
        h.detach()

    def test_drift_and_bad_slot_fail_open_for_native(self):
        r=V2()
        h=hook(r)
        h.attach()
        r.batch.local=[-1,2]
        r.sample(scores(),r.batch)
        self.assertEqual(h.reason,'EFFECT_SLOT')
        self.assertEqual(r.sampler.calls,1)
        old=r.sampler
        r.sampler=V2Sampler()
        with self.assertRaisesRegex(ValueError,'OWNER'):
            h.detach()
        r.sampler=old
        h.detach()

    def test_preexisting_override_and_failure_once(self):
        r=V1()
        calls=[]
        def existing(logits,sampling_metadata):
            calls.append(1)
            raise RuntimeError('native')
        r.sampler.sample=existing
        h=hook(r)
        h.attach()
        with self.assertRaisesRegex(RuntimeError,'native'):
            r._sample(scores())
        self.assertEqual(calls,[1])
        self.assertFalse(h.pending)
        h.detach()
        self.assertIs(r.sampler.sample,existing)

    def test_busy_concurrent_clean_and_duplicate(self):
        r=V1()
        barrier,release=threading.Event(),threading.Event()
        def blocked(logits,sampling_metadata):
            barrier.set()
            release.wait(4)
            return logits
        r.sampler.sample=blocked
        h=hook(r)
        h.attach()
        t=threading.Thread(target=r._sample,args=(scores(),))
        t.start()
        self.assertTrue(barrier.wait(2))
        try:
            with self.assertRaisesRegex(ValueError,'BUSY'):
                h.detach()
        finally:
            release.set()
            t.join()
        h.detach()

    def test_normal_width_is_not_a_draft(self):
        r=V2()
        r.num_speculative_steps=0
        r.decode_query_len=r.sampler.num_speculative_tokens=1
        h=hook(r)
        h.attach()
        register(r)
        self.assertEqual(r.sample(scores(),r.batch).tolist(),[2,4])
        h.detach()
        r.num_speculative_steps=1
        with self.assertRaisesRegex(ValueError,'DECODING_MODE'):
            hook(r)
        r.num_speculative_steps=0
        r.decode_query_len=2
        with self.assertRaisesRegex(ValueError,'DECODING_MODE'):
            hook(r)

    def test_spec_and_replay(self):
        r=V2()
        r.sampler.trace_replay_state=object()
        with self.assertRaisesRegex(ValueError,'REPLAY'):
            hook(r)
        r.sampler.trace_replay_state=None
        h=hook(r)
        h.attach()
        r.batch.num_draft_tokens=1
        r.sample(scores(),r.batch)
        self.assertEqual(h.counts['unsupported_draft'],1)
        self.assertEqual(h.counts['calls'],0)
        h.detach()

    def test_actual_sampler_never_called(self):
        r=V2()
        r.sample=lambda hidden_states,input_batch:None
        h=hook(r)
        h.attach()
        self.assertIsNone(r.sample(scores(),r.batch))
        self.assertEqual(h.counts['no_sample_call'],1)
        self.assertEqual(h.counts['calls'],0)
        h.detach()

class TestEnds(unittest.TestCase):
    def test_budget_zero_reorder_reuse(self):
        r=V1()
        h=hook(r)
        h.attach()
        b=r.input_batch
        b.sampling_metadata.thinking_budget_state_holder=NS(has_tracked_requests=lambda:True)
        r.requests['a'].sampling_params.thinking_token_budget=0
        r.requests['b'].sampling_params.thinking_token_budget=None
        self.assertEqual(r._sample(scores()).tolist(),[0,2])
        self.assertEqual(set(h.tail),{'b'})
        b.req_ids=['b','a']
        b.prev_req_id_to_index={'a':0,'b':1}
        b.req_output_token_ids=[[-1,-1],[-1,-1]]
        b.prev_sampled_token_ids=torch.tensor([[3],[4]])
        r.requests['a'].sampling_params.thinking_token_budget=1
        self.assertEqual(r._sample(scores()).tolist(),[4,0])
        self.assertEqual(h.tail['b'][2],(2,4))
        r.requests['b']=NS(sampling_params=NS(thinking_token_budget=None))
        b.req_output_token_ids=[[-1,-1,-1],[-1]]
        self.assertEqual(r._sample(scores()).tolist(),[4,0])
        self.assertEqual(h.tail['b'][2],(4,))
        del r.requests['b'].sampling_params.thinking_token_budget
        self.assertEqual(r._sample(scores()).tolist(),[0,0])
        self.assertEqual(h.counts['eligible'],3)
        self.assertFalse(h.tail)
        h.detach()
        self.assertNotIn('_sample',vars(r))

    def test_stop_columns_all_effects(self):
        from dcatpfi_tools.effect_sampling import _with_stops
        for name in NAMES:
            for kind in LEVELS:
                p=NS(stop_token_ids=[8,4],ignore_eos=True,min_tokens=4)
                rows=[_with_stops(Row('case',i,42,(4,)),p,(7,),W,i) for i in range(64)]
                d=Distribution(kind,name,'high',Tokenizer(),W,(7,))
                x=scores(len(rows))
                x[:,[4,7,8]]=-9.
                y,n,_=d.apply(x,rows)
                self.assertEqual(n>0,name!=NAMES[0])
                self.assertTrue(x[:,[4,5,7,8,10,11]].equal(y[:,[4,5,7,8,10,11]]))
                if name==NAMES[2]:
                    self.assertTrue((y[:,9]>x[:,9]).any())
                    self.assertTrue(torch.equal(x[:,8],y[:,8]))
                x[:,8]=2.
                self.assertTrue(x[4:].equal(d.apply(x,rows)[0][4:]))

    def test_all_effects_unknown_or_reused_slot(self):
        for name in NAMES:
            r=V2()
            h=hook(r,name)
            h.attach()
            r.sample(scores(),r.batch)
            self.assertEqual(h.counts['unknown_stop_policy'],2)
            self.assertEqual(h.counts['eligible'],0)
            register(r)
            r.sampler.add_request(2,NS(stop_token_ids=[2]))
            r.sample(scores(),r.batch)
            self.assertEqual(h.counts['eligible'],2)
            self.assertEqual(float(r.sampler.seen[0,2]),0.)
            h.detach()
            self.assertFalse(h.stop_slots)
            self.assertNotIn('add_request',vars(r.sampler))

    def test_promotion_and_near_stop_owned_by_runner(self):
        d=Distribution('MRv2',NAMES[3],'high',Tokenizer(),W,(7,))
        rows=[Row('a',i,42,()) for i in range(36)]
        raw=scores(len(rows))
        raw[:,0]=3.
        for eos in (3.1,2.95,1.55):
            raw[:,7]=eos
            out,m,n=d.apply(raw,rows)
            self.assertTrue(out.equal(raw))
            self.assertEqual((m,n),(0,0))
        self.assertGreater(d.end_skips,0)
        raw[:,7]=-torch.inf
        self.assertGreater(d.apply(raw,rows)[1],0)

    def test_stop_ids_minimum_and_ignored_eos(self):
        from dcatpfi_tools.effect_sampling import _with_stops
        p=NS(ignore_eos=False,stop_token_ids=[3],all_stop_token_ids=[3,7,8],
             min_tokens=3,eos_token_id=7)
        row=Row('a',4,2,())
        def guard(n):
            return _with_stops(row,p,(7,),W,n)
        self.assertEqual(guard(2).termination,())
        self.assertEqual(guard(3).termination,(3,7,8))
        p.ignore_eos=True
        self.assertEqual(guard(3).termination,(3,))
        self.assertEqual(guard(3).reserved,(3,7,8))
        raw=scores(40)
        raw[:,7]=2.
        raw[:,3]=3.
        d=Distribution('MRv1',NAMES[3],'high',Tokenizer(),W,(7,))
        from dataclasses import replace
        policy=guard(4)
        rows=[replace(policy,position=i) for i in range(40)]
        self.assertTrue(raw.equal(d.apply(raw,rows)[0]))
        raw[:,3]=-torch.inf
        out,n,_=d.apply(raw,rows)
        self.assertGreater(n,0)
        self.assertTrue(out[:,[3,7,8]].equal(raw[:,[3,7,8]]))

    def test_reassigned_slot_unknown_and_cleanup(self):
        r=V2()
        h=hook(r,NAMES[3])
        add=r.sampler.add_request
        h.attach()
        p=NS(stop_token_ids=[9])
        r.sampler.add_request(2,p)
        row=Row('a',1,2,())
        p.stop_token_ids.clear()
        self.assertIn(9,h.guard(row,2,0).reserved)
        self.assertIsNone(h.guard(Row('b',1,2,()),2,0))
        r.sampler.req_states.index_to_req_id[2]='new'
        r.sampler.add_request(2,NS(stop_token_ids=[0]))
        self.assertIsNone(h.guard(row,2,1))
        self.assertEqual(h.guard(Row('new',1,2,()),2,0).termination,(0,7))
        h.detach()
        self.assertFalse(h.stop_slots)
        self.assertEqual(add,r.sampler.add_request)

    def test_neighbor_gap_span_and_local_dispersion(self):
        d=Distribution('MRv2',NAMES[3],'low',Tokenizer(),W,(7,))
        a=torch.tensor([[40.,18,17,16,14,13,12,11,10,9,8,7],
                        [40.,39,17,16,14,13,12,11,10,9,8,7],
                        [40.,39,38,37,14,13,12,11,10,9,8,7]])
        def penalty(x,std=1.):
            _,change=d._degrade(x,x.topk(W),torch.tensor(std),Row('a',1,2,()))
            return change[0].item()
        self.assertTrue(penalty(a[0])<penalty(a[1])<penalty(a[2]))
        self.assertLess(penalty(a[1],1.3),penalty(a[1]))
