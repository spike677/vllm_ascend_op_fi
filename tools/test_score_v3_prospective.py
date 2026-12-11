import copy,unittest
from score_v3_prospective import score

class Tests(unittest.TestCase):
    def fixture(self):
        pred=dict(status='FROZEN_PROSPECTIVE_V3',model='m',image='026',identity={'model_config_sha256':'c'},
            rows=[dict(internal_name=str(i),public_name='same' if i<2 else str(i),state=s) for i,s in enumerate(('EXPECTED_OPEN','EXPECTED_CLOSED','EXPECTED_OPEN','EXPECTED_CLOSED'))])
        base=dict(model='m',image='026',model_config_sha256='c',reviewed=True,receipt_sha256='a'*64,all_workers_proven=True)
        obs=[dict(base,internal_name='0',status='PASSED',injection_proven=True,recovery_proven=True),dict(base,internal_name='1',status='REFUSED_BEFORE_ARM',unchanged_before_arm=True),dict(base,internal_name='2',status='FAILED',cause='adapter_defect')]
        return pred,obs
    def test_missing_and_duplicate_public_names_never_inflate_score(self):
        p,o=self.fixture();s=score(p,o)
        self.assertEqual(s['counts']['decided'],3);self.assertEqual(s['counts']['matched'],2)
        self.assertEqual(s['decision_coverage'],.75);self.assertEqual(s['counts']['NOT_OBSERVED'],1)
        self.assertEqual(s['counts']['PREDICTED_OPEN_BUT_VALIDATION_FAILED'],1)
    def test_partial_pass_wrong_environment_and_duplicate_refused(self):
        for mode in ('partial','identity','duplicate','review'):
            p,o=self.fixture()
            if mode=='partial':o[0]['recovery_proven']=False
            if mode=='identity':o[0]['model_config_sha256']='other'
            if mode=='duplicate':o.append(copy.deepcopy(o[0]))
            if mode=='review':o[0]['reviewed']=False
            with self.subTest(mode=mode),self.assertRaises(AssertionError):score(p,o)
    def test_failed_closed_and_unresolved_are_not_agreements(self):
        p,o=self.fixture();o[1]['status']='FAILED';o[2]['status']='UNRESOLVED'
        s=score(p,o);self.assertEqual(s['counts']['decided'],1)
        self.assertEqual(s['same_granularity_agreement'],1);self.assertEqual(s['decision_coverage'],.25)

if __name__=='__main__':unittest.main()
