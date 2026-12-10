import copy
import unittest
from dcatpfi_tools.b3_window_recovery import calibrate,assess


def result(i,sha='a',members=(0,1,2,3)):
    return dict(nonfinite=False,output_sha256=sha*64,request_ids=['request-'+str(i)],
                output=dict(logits=[dict(rank=r) for r in members]))


class WindowRecoveryTests(unittest.TestCase):
    def envelope(self,noisy=False):
        return calibrate(result(0),[result(1),result(2,'b' if noisy else 'a'),result(3)],'id',(0,1,2,3))

    def test_stable_clean_retains_bitwise_requirement(self):
        e=self.envelope()
        self.assertTrue(assess(result(4),e,'id',(0,1,2,3),phase='restored')['passed'])
        self.assertFalse(assess(result(4,'b'),e,'id',(0,1,2,3),phase='restored')['passed'])

    def test_known_fluctuation_has_no_nll_interval(self):
        e=self.envelope(True);x=result(4,'z')
        x['nll_scores']=[dict(auxiliary_only=1000)]
        out=assess(x,e,'id',(0,1,2,3),phase='restored')
        self.assertTrue(out['passed']);self.assertFalse(out['internal_recovery_claimed'])
        self.assertNotIn('requests',e);self.assertNotIn('tolerance_recovery',out)

    def test_missing_worker_nonfinite_or_old_request_not_accepted(self):
        e=self.envelope(True)
        for x in (result(4,members=(0,1,2)),result(2),dict(result(4),nonfinite=True)):
            with self.assertRaises(ValueError):assess(x,e,'id',(0,1,2,3),phase='restored')

    def test_classification_cannot_be_changed_after_failure(self):
        e=self.envelope();e['method']='observed_fluctuation_function_check'
        with self.assertRaisesRegex(ValueError,'SHA'):assess(result(4,'z'),e,'id',(0,1,2,3),phase='restored')

    def test_independent_rounds_and_identity_required(self):
        for rounds in ([result(1)]*3,[result(1),result(2)]):
            with self.assertRaises(ValueError):calibrate(result(0),rounds,'id',(0,1,2,3))
        with self.assertRaisesRegex(ValueError,'IDENTITY'):
            assess(result(4),self.envelope(),'other',(0,1,2,3),phase='restored')

if __name__=='__main__':unittest.main()
