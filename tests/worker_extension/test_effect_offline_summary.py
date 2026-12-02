import unittest
from tools.effect_offline_summary import summarize,prompt_summary


class OfflineSummary(unittest.TestCase):
    def record(self):
        stats=dict(base_nll=1.,fault_nll=2.,same_prefix=True,kl_base_fault=.2,js=.1,
            relative_l2=.5,top1_equal=False,baseline_token_fault_rank=7,
            fault_nonfinite=dict(nan=0,posinf=0,neginf=0))
        return dict(mechanism='18.api_half',owner='a',workers=[dict(rank=0,phases=[
            dict(phase='fault',logits=[dict(logical_request='q',position=0,statistics=stats)]),
            dict(phase='fault_tf',teacher_forcing=True,logits=[dict(position=0,statistics=dict(stats,fault_nll=100.)),dict(position=1,statistics=stats)])])],
            generation=[dict(base_text='a',fault_text='b',first_divergence=2)],answers=[dict(answer_review='changed')])

    def test_nll_excludes_prefill_and_uses_forced_same_prefix_only(self):
        out=summarize(self.record())
        self.assertEqual(out['delta_nll_mean'],1.)
        self.assertAlmostEqual(out['ppl_ratio'],2.718281828)
        self.assertEqual(out['forced_decode_positions'],1)
        self.assertEqual(out['first_divergent_token'],2)

    def test_nonfinite_never_produces_finite_nll_or_kl_conclusion(self):
        r=self.record();r['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_nonfinite']['nan']=3
        out=summarize(r)
        self.assertIsNone(out['ppl_ratio']);self.assertIsNone(out['kl']['mean'])
        self.assertEqual(out['nonfinite_count'],3)
        self.assertEqual(out['nll_reason'],'NONFINITE_FAULT_LOGITS')

    def test_api_prompt_uses_matched_tokens_not_decode_statistics(self):
        import copy
        base=[dict(logical_request='q',reference_sha256='a'*64,
                   positions=[dict(position=0,token_id=42,nll=2.),dict(position=1,token_id=43,nll=4.)])]
        fault=copy.deepcopy(base);fault[0]['positions'][0]['nll']=6.
        prompt=dict(api_supported=True,phases=dict(baseline=base,fault=fault))
        self.assertEqual(prompt_summary(prompt)['delta_mean'],2.)
        fault[0]['positions'][0]['token_id']=99
        self.assertIsNone(prompt_summary(prompt)['delta_mean'])

    def test_missing_forced_stat_is_not_silently_dropped(self):
        r=self.record();p=r['workers'][0]['phases'][1]
        p['logits'].append(dict(position=2,statistics=dict(same_prefix=True,base_nll=1.,fault_nll=None)))
        result=summarize(r)
        self.assertEqual(result['nll_reason'],'FORCED_DECODE_NLL_INCOMPLETE')
        self.assertIsNone(result['ppl_ratio'])

    def test_answer_review_counts_group_real_structured_labels_not_answer_text(self):
        r=self.record();r['answers']=[
            dict(answer_review=dict(label='TRUNCATED_REVIEW_REQUIRED',actual_answer='4')),
            dict(answer_review=dict(label='TRUNCATED_REVIEW_REQUIRED',actual_answer='18')),
            dict(answer_review=dict(label='MATCHES_FIXED_ANSWER')),
            dict(answer_review='legacy-label'),dict(answer_review=None)]
        self.assertEqual(summarize(r)['answer_review_counts'],
            dict(TRUNCATED_REVIEW_REQUIRED=2,MATCHES_FIXED_ANSWER=1,**{'legacy-label':1,'UNREVIEWED':1}))
