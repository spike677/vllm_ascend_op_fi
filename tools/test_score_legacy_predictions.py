import unittest
from score_legacy_predictions import score
import test_score_v3_history as history_fixtures


class Tests(unittest.TestCase):
    def fixture(self):
        current,observations=history_fixtures.Tests().fixture()
        legacy=dict(id='m-026-frozen',schema='dcat.frozen-composition-prediction.v2',prediction_frozen_before_new_runtime_results=True,model_deployment_config_sha256='c',image_digest='sha256:'+'b'*64,faults=[])
        for i,row in enumerate(current['rows']):
            legacy['faults'].append(dict(internal_name=row['internal_name'],public_name=row['public_name'],conditions={str(k):{'state':'MATCHED' if i in (0,2) else 'UNKNOWN'} for k in range(5)},static_gate={'eligible_for_role_trial':i in (0,2)}))
        for row in observations:row['image_digest']=legacy['image_digest']
        return legacy,current,observations

    def test_unknown_refusal_not_scored_as_correct(self):
        l,c,o=self.fixture();result=score(l,c,o)['first_attempt']
        self.assertEqual(result['counts']['UNKNOWN'],2)
        self.assertEqual(result['counts']['decided'],2)
        self.assertEqual(result['same_granularity_agreement'],.5)
        self.assertIsNone(result['rows'][1]['agreement'])

    def test_repair_does_not_erase_first_failure(self):
        l,c,o=self.fixture();r=score(l,c,list(reversed(o)))
        self.assertEqual(r['first_attempt']['same_granularity_agreement'],.5)
        self.assertEqual(r['latest_reviewed_attempt']['same_granularity_agreement'],1)

    def test_wrong_model_config_image_and_unreviewed_state_refuse(self):
        for mode in ('model','config','image','state','partial'):
            l,c,o=self.fixture()
            if mode=='model':l['id']='glm5-026-other'
            elif mode=='config':l['model_deployment_config_sha256']='other'
            elif mode=='image':o[0]['image_digest']='other'
            elif mode=='state':l['faults'][0]['conditions']['0']['state']='UNSUPPORTED'
            elif mode=='partial':o[0]['recovery_proven']=False
            with self.subTest(mode=mode),self.assertRaises(AssertionError):score(l,c,o)


if __name__=='__main__':unittest.main()
