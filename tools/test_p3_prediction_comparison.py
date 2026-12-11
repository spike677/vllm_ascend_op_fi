import unittest
from p3_prediction_comparison import compare
class Comparisons(unittest.TestCase):
    def test_identity_and_coverage_not_inflated_by_repeats(self):
        p={'variants':[dict(public_name='a',internal_name='a1',prediction='CANDIDATE_SUPPORTED',reason='source'),
                       dict(public_name='a',internal_name='a2',prediction='ADAPTER_REQUIRED',reason='gap')]}
        e=dict(public_name='a',internal_name='a1',row=1)
        yes=dict(same_granularity=True,result='PASSED')
        no=dict(same_granularity=True,result='REFUSED')
        r=compare(p,[(e,yes),(e,no),(e,dict(yes,same_granularity=False))])
        self.assertEqual(r['coverage'],.5);self.assertEqual(r['observations'],2)
        self.assertEqual(r['agreement'],.5);self.assertEqual(r['predicted_supported_but_failed'],1)
    def test_missing_prediction_cannot_be_guessed(self):
        with self.assertRaises(KeyError):
            compare({'variants':[]},[(dict(public_name='a',internal_name='x',row=1),dict(same_granularity=True,result='PASSED'))])
    def test_historical_pass_is_supported_but_unknown_status_rejected(self):
        p={'variants':[dict(public_name='a',internal_name='x',prediction='CANDIDATE_SUPPORTED',reason='source')]}
        e=dict(public_name='a',internal_name='x',row=1)
        self.assertEqual(compare(p,[(e,dict(same_granularity=True,result='INDEPENDENTLY_PASSED'))])['agreement'],1)
        with self.assertRaisesRegex(AssertionError,'UNKNOWN_RESULT_STATUS'):
            compare(p,[(e,dict(same_granularity=True,result='RUNNING'))])
if __name__=='__main__':unittest.main()
