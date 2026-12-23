"""Private argument handoff, native observation and rollback for isolated NaN runs."""
from types import SimpleNamespace as NS
import unittest
import torch

from dcatpfi_tools.effect_distribution import NAN
from dcatpfi_tools.effect_nan import NanSampling
from test_effect_sampling import V1, V1Sampler, V2, V2Sampler, W, Tokenizer, scores


def diagnostic(r):
    return NanSampling(r,Tokenizer(),W,(7,),13,NAN,'high')


class Probe(V2Sampler):
    compute_nans=True
    stop=False
    def get_logprobs_dims(self,idx):
        return None

    def __call__(self, logits, batch):
        self.outer=logits
        counts=logits.isnan().sum(1) if self.compute_nans else None
        if self.stop:
            raise RuntimeError('native abort')
        ix=batch.idx_mapping
        self.sample(logits,ix,ix,batch.idx_mapping_np,batch.positions,None,ix*0,None)
        return NS(num_nans=counts)


class DiagnosticRunner(V2):
    def __init__(self):
        super().__init__()
        self.sampler=Probe()
        b=self.batch
        b.positions=torch.tensor(b.p)
        b.logits_indices=torch.arange(2)
        b.expanded_idx_mapping=b.idx_mapping=torch.tensor(b.local)
        b.expanded_local_pos=b.idx_mapping*0

    def sample(self,hidden_states,input_batch):
        return self.sampler(hidden_states,input_batch)


class CountV1(V1):
    def __init__(self):
        super().__init__()
        self.input_batch.num_reqs=2
        self.sampler=V1Sampler()

    def _sample(self,logits,spec_decode_metadata=None):
        return self.sampler(logits=logits[:2],sampling_metadata=self.input_batch.sampling_metadata)

    def _bookkeeping_sync(self,sampler_output,logits,spec_decode_metadata):
        self.book=logits
        return {},logits.isnan().sum(1)


class NaNTests(unittest.TestCase):
    def test_crop_and_handoff(self):
        r=CountV1()
        saved=r.sampler
        h=diagnostic(r)
        h.attach()
        raw=scores(4)
        r.num_discarded_requests=1
        out=r._sample(raw)
        self.assertEqual(h.pending,1)
        with self.assertRaisesRegex(ValueError,'BUSY'):
            h.detach()
        _,counts=r._bookkeeping_sync(out,raw,None)
        self.assertEqual(counts.tolist(),[1,0])
        self.assertEqual(r.book.shape,(2,W))
        self.assertEqual(h.counts['native_nans'],1)
        self.assertEqual(h.counts['decision_nans'],1)
        self.assertTrue(raw.equal(scores(4)))
        h.detach()
        self.assertIs(r.sampler,saved)
        self.assertEqual(r._bookkeeping_sync(r._sample(raw),raw,None)[1].tolist(),[0]*4)

    def test_no_cross_step_stats(self):
        r=CountV1()
        h=diagnostic(r)
        h.attach()
        raw=scores(4)
        out=r._sample(raw)
        r._bookkeeping_sync(out,raw.clone(),None)
        self.assertEqual(h.reason,'EFFECT_NAN_HANDOFF')
        self.assertTrue(r.book.equal(raw))
        h.detach()

    def test_preexisting_and_disjoint_scores(self):
        from test_effect_sampling import register
        r=DiagnosticRunner()
        s=r.sampler
        h=diagnostic(r)
        h.attach()
        register(r)
        raw=scores()
        raw[0,3]=torch.nan
        out=r.sample(raw,r.batch)
        self.assertEqual(out.num_nans.tolist(),[1,1])
        self.assertEqual(h.counts['changed_scores'],1)
        self.assertEqual(h.counts['original_nan'],1)
        self.assertEqual(h.observation()['native'],'verified')
        self.assertEqual(h.counts['decision_nans'],2)
        self.assertEqual(h.counts['original_neginf'],2)
        self.assertEqual(raw.isnan().sum(1).tolist(),[1,0])
        s.get_logprobs_dims=lambda _: (1,1)
        r.sample(scores(),r.batch)
        self.assertFalse(s.outer.isnan().any())
        self.assertEqual(h.counts['skipped_logprobs'],1)
        self.assertEqual(h.counts['changed_scores'],1)
        h.detach()

    def test_no_eligible_stop_or_unregistered_slot(self):
        r=DiagnosticRunner()
        h=diagnostic(r)
        h.attach()
        # a has only one content option besides the protected token.
        # b is an older request with no observed registration.
        r.sampler.add_request(2,NS(stop_token_ids=[0],min_tokens=12))
        x=scores()
        x[0,2:]=-torch.inf
        res=r.sample(x,r.batch)
        self.assertEqual(res.num_nans.tolist(),[0,0])
        self.assertEqual(h.counts['unknown_stop_policy'],1)
        self.assertEqual(h.observation()['decision'],'no_change')
        h.detach()

    def test_mixed_budget_and_disabled_bookkeeping(self):
        r=CountV1()
        s=r.sampler
        s.compute_nans=False
        r.requests['a'].sampling_params.thinking_token_budget=0
        r.requests['b'].sampling_params.thinking_token_budget=None
        r.input_batch.sampling_metadata.thinking_budget_state_holder=NS(has_tracked_requests=lambda:True)
        r._bookkeeping_sync=lambda sampler_output,logits,spec_decode_metadata:({},None)
        h=diagnostic(r)
        h.attach()
        x=scores()
        out=r._sample(x)
        self.assertEqual(h.pending,1)
        self.assertEqual(s.seen.isnan().sum(1).tolist(),[0,1])
        r._bookkeeping_sync(out,x,None)
        self.assertFalse(h.pending)
        self.assertIsNone(h.handoff)
        self.assertEqual(h.observation()['native'],'disabled')
        self.assertEqual(h.observation()['decision'],'verified')
        h.detach()

    def test_missing_mismatch_and_protected_token(self):
        for bad,expected in ((None,'absent'),(torch.zeros(2),'mismatch')):
            r=DiagnosticRunner()
            class Incomplete(Probe):
                def __call__(self,logits,batch):
                    super().__call__(logits,batch)
                    return NS(num_nans=bad)
            r.sampler=Incomplete()
            h=diagnostic(r)
            h.attach()
            for slot in r.batch.local:
                r.sampler.add_request(slot,NS(stop_token_ids=[0],min_tokens=20))
            x=scores()
            r.sample(x,r.batch)
            self.assertEqual(h.observation()['native'],expected)
            self.assertEqual(h.observation()['decision'],'verified')
            self.assertTrue(r.sampler.outer[:,0].equal(x[:,0]))
            self.assertTrue(x.equal(scores()))
            h.detach()

    def test_enabled_disabled_and_existing_inf(self):
        r=DiagnosticRunner()
        s=r.sampler
        h=diagnostic(r)
        h.attach()
        from test_effect_sampling import register
        register(r)
        raw=scores()
        raw[1,2]=torch.inf
        answer=r.sample(raw,r.batch)
        self.assertEqual(answer.num_nans.tolist(),[1,0])
        self.assertFalse(raw.isnan().any())
        self.assertTrue(torch.equal(s.outer[:,[5,7,10,11]],raw[:,[5,7,10,11]]))
        self.assertEqual((h.counts['original_posinf'],h.counts['original_neginf']),(1,2))
        s.compute_nans=False
        self.assertIsNone(r.sample(raw,r.batch).num_nans)
        self.assertEqual(h.counts['statistics_disabled'],1)
        self.assertEqual(h.observation()['native'],'mixed')
        self.assertEqual(h.counts['decision_nans'],2)
        self.assertEqual(h.counts['native_nans'],1)
        h.detach()
        self.assertIs(r.sampler,s)
        self.assertNotIn('sample',vars(s))
        r.sample(raw,r.batch)
        self.assertEqual(h.counts['calls'],2)

    def test_protect_raw_and_draft(self):
        r=DiagnosticRunner()
        s=r.sampler
        h=diagnostic(r)
        h.attach()
        s.get_logprobs_dims=lambda idx:(3,0)
        x=scores()
        r.sample(x,r.batch)
        self.assertEqual(h.counts['skipped_logprobs'],1)
        r.batch.num_draft_tokens=1
        r.sample(x,r.batch)
        self.assertFalse(s.outer.isnan().any())
        self.assertEqual(h.counts['changed'],0)
        h.detach()

    def test_native_refusal_is_not_retried(self):
        r=DiagnosticRunner()
        s=r.sampler
        h=diagnostic(r)
        h.attach()
        from test_effect_sampling import register
        register(r)
        s.stop=True
        with self.assertRaisesRegex(RuntimeError,'native abort'):
            r.sample(scores(),r.batch)
        self.assertEqual(h.counts['native_exception'],1)
        self.assertEqual(h.pending,0)
        h.detach()
        self.assertIs(r.sampler,s)

    def test_only_installed_owner(self):
        r=DiagnosticRunner()
        h=diagnostic(r)
        h.attach()
        saved=r.sampler
        r.sampler=Probe()
        with self.assertRaisesRegex(ValueError,'OWNER'):
            h.detach()
        r.sampler=saved
        h.detach()

    def test_disable_diagnostics_without_opt_in(self):
        with self.assertRaisesRegex(ValueError,'NAN_MODE'):
            NanSampling(DiagnosticRunner(),Tokenizer(),W,(7,),13,NAN,'low')

    def test_incomplete_v2_row_and_zero_vocabulary_support(self):
        r=DiagnosticRunner()
        s=r.sampler
        h=diagnostic(r)
        h.attach()
        from test_effect_sampling import register
        register(r)
        raw=scores()
        raw[1,:]=-torch.inf
        r.batch.positions[0]=1
        out=r.sample(raw,r.batch)
        self.assertEqual(out.num_nans.tolist(),[0,0])
        self.assertEqual(h.counts['changed'],0)
        # The native sampler masks column 6 in-place on its private copy.
        self.assertTrue(raw[0,6].isfinite())
        self.assertTrue(s.outer[0,6].isneginf())
        self.assertFalse(s.outer.isnan().any())
        h.detach()
