import copy,pathlib,sys,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'b3_full_20261205'))
from v11_regression_review import check_requests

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

if __name__=='__main__':unittest.main()
