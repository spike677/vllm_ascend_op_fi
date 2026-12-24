"""Linear MRv2 target verification. No hardware, drafter or acceptance kernel."""
from types import SimpleNamespace as NS
import unittest

import torch

import test_effect_client as rpc
from test_effect_muse import Run, NAMES, W, register, scores
from dcatpfi_tools.effect_sampling import Sampling
from dcatpfi_tools.effect_worker import _create


class Linear(Run):
    """A native call can verify fewer tokens than the configured limit."""
    def __init__(self, method, capacity, actual=None, accepted=0, local=None):
        super().__init__(accepted,local)
        n=capacity if actual is None else actual
        self.spec=NS(num_speculative_tokens=capacity)
        if method is not None:
            self.spec.method=method
        self.decode_query_len=capacity+1
        self.num_speculative_steps=self.rejection_sampler.num_speculative_steps=capacity
        self.batch.num_draft_tokens=n
        self.batch.num_draft_tokens_per_req=[n,0]
        self.batch.cu_num_logits_np=[0,n+1,n+2]
        self.n=n
        self.drafts=torch.tensor([3]+[4]*n)
        self.raw_drafts=torch.randn(3,capacity,W)
        self.speculator=NS(draft_logits=self.raw_drafts)
        self.mask=None
        self.offsets=torch.tensor([0,n+1])
        self.pos_axis=torch.arange(4,n+5)
        self.mode='linear'
        self.calls=[]

    def sample(self,hidden_states,input_batch,grammar_output=None):
        b=input_batch
        if self.batch_sharder is not None:
            b=self.batch_sharder.shard_sampler_inputs(b,grammar_output)[0]
        for slot in b.idx_mapping_np:
            idx=torch.tensor([slot])
            if slot==0 or not self.n:
                start=0 if slot==2 else -1
                arg=hidden_states[start].unsqueeze(0)
                pos=torch.tensor([4 if slot==2 else 2])
                if self.n and 2 in b.idx_mapping_np:
                    self.rejection_sampler._verify(arg,self.speculator.draft_logits,torch.tensor([4]),
                        pos,torch.tensor([0,1]),idx,[slot],idx,torch.tensor([0]))
                else:
                    self.sampler.sample(arg,idx,idx,[slot],pos,torch.tensor([3]),torch.tensor([0]),None)
                continue
            x=hidden_states[:self.n+1]
            local=torch.arange(len(x))
            cache=self.speculator.draft_logits
            self.calls.append((cache,self.drafts))
            if self.mode=='bypass':
                self.sampler.apply_sampling_params(x,idx.expand(len(x)),idx,[slot],
                        self.pos_axis,self.drafts,local,None)
            else:
                self.rejection_sampler._verify(x,cache,self.drafts,self.pos_axis,self.offsets,
                        idx,[slot],idx.expand(len(x)),local,self.mask)
        a=self.accepted
        w=self.decode_query_len
        tokens=[4]*a+[2]+[-1]*(w-a-1)
        return (NS(sampled_token_ids=torch.tensor([tokens,[4]+[-1]*(w-1)])),
                torch.tensor([a+1,1]),torch.tensor([self.n-a,0]))


def activate(r):
    h=Sampling(r,r.tokenizer,W,[7],3,NAMES[0],'high',spec=r.spec)
    h.attach()
    register(r)
    return h


class LinearCPU(unittest.TestCase):
    def test_names_do_not_grant_or_restrict(self):
        for method,cap in [('mtp',1),('eagle',3),('eagle3',8),('dflash',5),('other',2),(None,3)]:
            for actual in {1,cap,max(cap-2,1)}:
                for a in {0,actual}:
                    with self.subTest(method=method,capacity=cap,actual=actual,accepted=a):
                        r=Linear(method,cap,actual,a)
                        r.spec.speculative_token_tree=str([(0,)*i for i in range(1,cap+1)])
                        h=activate(r)
                        self.assertEqual(h.sampling_report()['verification'],'unverified')
                        raw=scores(actual+2)
                        drafts=r.raw_drafts.clone()
                        observed=[]
                        base=h.algorithm.apply
                        def trace(x,rows,**opts):
                            observed.extend(t.tail for t in rows)
                            return base(x,rows,**opts)
                        h.algorithm.apply=trace
                        out=r.sample(raw,r.batch)
                        self.assertIsNone(h.reason)
                        self.assertEqual(h.sampling_report()['verification'],'observed')
                        self.assertEqual(h.sampling_report()['draft_method'],method)
                        self.assertEqual(h.counts['accepted_drafts'],a)
                        self.assertEqual(h.counts['eligible'],a+2)
                        self.assertEqual(h.counts['rejected_suffix'],actual-a)
                        self.assertTrue(torch.equal(raw,scores(actual+2)))
                        self.assertTrue(torch.equal(drafts,r.raw_drafts))
                        self.assertEqual(len(r.calls),1)
                        self.assertIs(r.calls[0][0],r.raw_drafts)
                        self.assertIs(r.calls[0][1],r.drafts)
                        self.assertEqual(r.drafts.tolist(),[3]+[4]*actual)
                        self.assertEqual(out[0].sampled_token_ids[0,:a+1].tolist(),[4]*a+[2])
                        self.assertEqual(observed[:actual+1],[(3,2,3)+(4,)*i for i in range(actual+1)])
                        r.sample(raw,r.batch)
                        self.assertEqual(observed[actual+2],(3,2,3))
                        h.detach()
                        self.assertNotIn('_verify',vars(r.rejection_sampler))
                        self.assertNotIn('apply_sampling_params',vars(r.sampler))

    def test_greedy_drafts_require_no_probability_cache(self):
        r=Linear('mtp',2,2,1)
        r.speculator.draft_logits=None
        h=activate(r)
        r.sample(scores(4),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.counts['accepted_drafts'],1)
        self.assertIsNone(r.calls[0][0])
        h.detach()

    def test_unused_verifier_result_is_not_observed(self):
        import functools
        r=Linear('eagle',2,2,1)
        original=r.rejection_sampler._verify
        @functools.wraps(original)
        def discard(logits,*args,**kw):
            original(logits,*args,**kw)
            return logits,None,None
        r.rejection_sampler._verify=discard
        h=activate(r)
        r.sample(scores(4),r.batch)
        self.assertEqual(h.reason,'EFFECT_VERIFY_RESULT')
        self.assertEqual(h.counts['verify_requests'],0)
        h.detach()

    def test_masked_suffix_never_becomes_history(self):
        r=Linear('mtp',4,4,1)
        r.mask=torch.tensor([3,4,-1,-1,-1])
        h=activate(r)
        r.sample(scores(6),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.counts['proposal_rows'],1)
        self.assertEqual(h.counts['placeholder_slots'],3)
        self.assertEqual(h.counts['eligible'],3)
        self.assertEqual(h.counts['unreturned_changed'],0)
        h.detach()

    def test_ordinary_step_is_not_verification(self):
        r=Linear('eagle3',8,0)
        h=activate(r)
        r.sample(scores(2),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.sampling_report()['verification'],'unverified')
        self.assertEqual(h.counts['ordinary_requests'],2)
        self.assertEqual(r.calls,[])
        h.detach()

    def test_incompatible_layout_or_dispatch_does_not_mutate(self):
        for code in ('DRAFT_SCHEDULE','VERIFY_BYPASSED','VERIFY_OFFSETS','SAMPLE_OFFSETS',
                     'DRAFT_ALIAS','AXIS','DRAFT_MASK','VERIFY_TARGET'):
            r=Linear('dflash',3)
            x=scores(5)
            if code=='DRAFT_SCHEDULE':
                r.batch.num_draft_tokens_per_req=[2,1]
            elif code=='VERIFY_BYPASSED':
                r.mode='bypass'
            elif code=='VERIFY_OFFSETS':
                r.offsets[1]=3
            elif code=='SAMPLE_OFFSETS':
                r.batch.cu_num_logits_np=[0,1,6]
            elif code=='DRAFT_ALIAS':
                r.speculator.draft_logits=x[:1]
            elif code=='AXIS':
                r.pos_axis[2]-=1
            elif code=='DRAFT_MASK':
                r.mask=torch.tensor([3,2,4,4])
            elif code=='VERIFY_TARGET':
                import functools
                original=r.rejection_sampler._verify
                @functools.wraps(original)
                def redirect(logits,*args,**kw):
                    return original(logits.clone(),*args,**kw)
                r.rejection_sampler._verify=redirect
            h=activate(r)
            r.sample(x,r.batch)
            self.assertEqual(h.reason,'EFFECT_'+code)
            self.assertEqual(h.sampling_report()['verification'],'incompatible')
            self.assertEqual(h.counts['eligible'],0)
            self.assertIsNone(h.algorithm.mask)
            h.detach()

    def test_hidden_or_nonlinear_verification_and_nan(self):
        for field,code in [('method','NONLINEAR_DRAFT'),('tokens','DECODING_MODE'),
                           ('hidden','VERIFY_INTERFACE'),('sharded','DRAFT_CACHE_LAYOUT')]:
            r=Linear('mtp',2)
            if field=='method':
                r.spec.speculative_token_tree='[(0,), (1,)]'
            elif field=='tokens':
                r.spec.num_speculative_tokens=3
            elif field=='sharded':
                r.speculator.draft_logits=NS(row_mapping=object())
            else:
                r.rejection_sampler._verify=lambda *args:None
            with self.assertRaisesRegex(ValueError,code):
                activate(r)
            self.assertNotIn('apply_sampling_params',vars(r.sampler))
        w=rpc.Native().workers[0]
        w.model_runner=Linear('eagle3',3)
        w.vllm_config.speculative_config=w.model_runner.spec
        with self.assertRaisesRegex(ValueError,'DECODING_MODE'):
            _create(w,'effect.nan','high',{},'generation')

    def test_mapped_cache_uses_live_tp_owners_and_inverse(self):
        for error in ('','DRAFT_OWNER','DRAFT_STALE'):
            r=Linear('eagle3',3,local=[2])
            owners={2:1,0:0}
            cache=NS(owners_of=lambda slots:([owners[k] for k in slots],None),
                     row_mapping=torch.tensor([-1,-1,0]),inverse_row_mapping=torch.tensor([2]),
                     values=r.raw_drafts)
            r.batch_sharder.tp_rank=1
            r.batch_sharder.tp_size=2
            r.batch_sharder.draft_logits=r.speculator.draft_logits=cache
            h=activate(r)
            if error=='DRAFT_OWNER':
                owners[2]=0
            if error=='DRAFT_STALE':
                cache.inverse_row_mapping[0]=1
            r.sample(scores(5),r.batch)
            if error:
                self.assertEqual(h.reason,'EFFECT_'+error)
                self.assertIsNone(h.algorithm.mask)
            else:
                self.assertIsNone(h.reason)
                self.assertEqual(h.counts['verify_requests'],1)
                owners[2]=0
                r.batch_sharder.local=[]
                r.sample(scores(5),r.batch)
                self.assertEqual(h.counts['empty_shard'],1)
            h.detach()

    def test_installed_controls_both_entries_and_all_ranks(self):
        c=rpc.Control()
        self.addCleanup(c.doCleanups)
        c.setUp()
        c.native=rpc.Native(groups=((3,1,0,2),))
        for label,cap in [('mtp',1),('eagle',3),('eagle3',8),('dflash',5)]:
            for w in c.native.workers:
                w.model_runner=Linear(label,cap,local={1:[0],2:[2]}.get(w.rank,[]))
                w.vllm_config.speculative_config=w.model_runner.spec
            for name in NAMES:
                for registry in (False,True):
                    start=c.run_cli('enable',name,registry=True) if registry else c.run_cli('inject '+name)
                    for w in c.native.workers:
                        r=w.model_runner
                        register(r)
                        r.sample(scores(cap+2),r.batch)
                    q=c.run_cli('status',name,registry=True) if registry else c.run_cli('query '+name)
                    self.assertEqual(q['generation'],start['generation'])
                    self.assertEqual(q['confirmation'],'all_groups')
                    self.assertTrue(all(w['sampling']['draft_method']==label for w in q['workers']))
                    self.assertEqual([w['rank'] for w in q['workers']
                                      if w['sampling']['verification']=='observed'],[2])
                    self.assertEqual(sum(w['counters'].get('eligible',0) for w in q['workers']),2)
                    off=c.run_cli('disable',name,registry=True) if registry else c.run_cli('clean '+name)
                    self.assertEqual(off['confirmation'],'all_groups')
                    self.assertTrue(all(w['phase']=='clean' and not w['pending'] and not w['attached']
                                        for w in off['workers']))
                    self.assertTrue(all('_verify' not in vars(w.model_runner.rejection_sampler)
                                        for w in c.native.workers))
