import copy,pathlib,sys,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'b3_full_20261205'))
from v11_regression_review import check_requests,check_daily_parameters

class RegressionReviewTests(unittest.TestCase):
    def fixture(self):
        base=dict(request=dict(prompt='test',request_id='a',seed=42,max_tokens=4),choices=[dict(text='four')],hashes={0:['a'*64],1:['a'*64]},nonfinite=False)
        fault=copy.deepcopy(base);fault['choices']=[dict(text='wrong')];fault['hashes']={0:['b'*64],1:['b'*64]}
        off=copy.deepcopy(base);off['request']['request_id']='recovery'
        return base,fault,off

    def test_answer_effect_and_exact_recovery(self):
        base,fault,off=self.fixture();self.assertTrue(check_requests(base,fault,off))
        self.assertFalse(check_requests(base,base,off))
        fault['nonfinite']=True;fault['choices']=[];self.assertTrue(check_requests(base,fault,off))

    def test_changed_request_or_one_rank_restore_cannot_pass(self):
        for change in ('seed','prompt','rank','nonfinite'):
            base,fault,off=self.fixture()
            if change in ('seed','prompt'):fault['request'][change]='different'
            elif change=='rank':off['hashes'][1]=['c'*64]
            else:off['nonfinite']=True
            with self.assertRaises(ValueError):check_requests(base,fault,off)

    def test_frozen_sampling_plan_and_request_match(self):
        item=dict(name='sampling.noise_bias',internal_name='b3.row24.sampling_noise_bias',temperature=1.0)
        for tokens in (4,8):
            request=dict(max_tokens=tokens,seed=42,temperature=1.0)
            check_daily_parameters(item,request,tokens)
            for key,value in (('temperature',0),('seed',43),('max_tokens',tokens+1)):
                with self.subTest(key=key),self.assertRaises(ValueError):
                    check_daily_parameters(item,{**request,key:value},tokens)

    def test_sampling_exception_cannot_extend_to_other_names_or_plans(self):
        item=dict(name='norm.output_gain',internal_name='b3.row18.api_half')
        request=dict(max_tokens=4,seed=42,temperature=0)
        check_daily_parameters(item,request,4)
        for altered in ({**item,'temperature':1},{**item,'name':'sampling.noise_bias'},
                        {**item,'internal_name':'b3.row24.sampling_noise_bias'}):
            with self.subTest(item=altered),self.assertRaises(ValueError):
                check_daily_parameters(altered,request,4)

    def test_sampling_recovery_still_requires_identical_request_and_rank_hashes(self):
        base,fault,off=self.fixture()
        for record in (base,fault,off):record['request']['temperature']=1.0
        self.assertTrue(check_requests(base,fault,off))
        off['request']['temperature']=0
        with self.assertRaises(ValueError):check_requests(base,fault,off)

if __name__=='__main__':unittest.main()
