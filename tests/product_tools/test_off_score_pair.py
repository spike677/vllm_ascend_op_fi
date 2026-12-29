"""An OFF control is not an ON score, even when the answers happen to match."""
import unittest
from tools.service_validation.off_score_pair import pair


def choice(*tokens, index=0):
    return dict(index=index, prompt_token_ids=[7, 3], token_ids=list(tokens),
                logprobs=dict(token_logprobs=[-0.5]*len(tokens)))


class PairedControl(unittest.TestCase):
    def test_scope_is_bound_to_the_deployed_semantic_version(self):
        from tools.service_validation.replay.scoring import permits_off_pair
        from tools.service_validation.service_trial21 import OUTPUT_WHEEL, REPLAY_OUTPUT_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL
        row=dict(row=39,public='matmul.accumulation_range',primitive='full_k_cancellation',semantic='3.0.0')
        self.assertTrue(permits_off_pair(RANGE_V41_WHEEL,row))
        for wrong in (OUTPUT_WHEEL,REPLAY_OUTPUT_WHEEL,RANGE_WHEEL,'unverified'):
            self.assertFalse(permits_off_pair(wrong,row))
        for patch in (dict(row=23),dict(public='projection.nonfinite'),dict(primitive='output_inf'),
                      dict(semantic='3.1.0')):
            self.assertFalse(permits_off_pair(RANGE_V41_WHEEL,dict(row,**patch)))
        old=dict(row=23,public='projection.nonfinite',primitive='output_inf',semantic='3.1.0')
        self.assertTrue(permits_off_pair(OUTPUT_WHEEL,old))
        self.assertFalse(permits_off_pair(REPLAY_OUTPUT_WHEEL,old))
        self.assertTrue(permits_off_pair(REPLAY_OUTPUT_WHEEL,dict(old,semantic='3.2.0')))

    def test_paired(self):
        first = choice(1, 2)
        result = pair([first], [first])
        self.assertEqual(result['effective'],2)
        self.assertEqual(result['baseline']['nll'],0.5)
        self.assertEqual(result['ppl_ratio'],1)
        self.assertNotIn('fault',result)

    def test_diverged(self):
        result = pair([choice(2,3,4)], [choice(2,5,4)])
        self.assertEqual(result['effective'],1)
        self.assertEqual(result['positions'][1]['reason'],'REFERENCE_TOKEN_NOT_SCORED')
        self.assertEqual(result['positions'][2]['reason'],'PREFIX_DIVERGED')

    def test_missing_invalid(self):
        for value in (None, float('nan'), float('-inf'), 0.1):
            result = pair([choice(1)], [dict(choice(1),logprobs=dict(token_logprobs=[value]))])
            self.assertEqual(result['effective'],0)
            self.assertNotIn('ppl_ratio',result)

    def test_alignment(self):
        for second in (choice(2, index=1), choice(1,2), dict(choice(1), prompt_token_ids=[7])):
            with self.assertRaisesRegex(ValueError,'PAIR_ALIGNMENT'):
                pair([choice(1)], [second])
