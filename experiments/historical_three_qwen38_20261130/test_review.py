import copy,unittest
from review import review

def fixture():
    runs=[]
    for label in ('baseline','baseline_repeat','fault','fault_repeat','recovery'):
        fault=label.startswith('fault')
        runs.append({'stage':label,'correct':[not fault]+[True]*7,
            'outputs':[{'text':'wrong' if fault else 'correct','finish_reason':'stop'} for _ in range(8)],
            'ranks':[{'rank':rank,'logits':[{'sha256':'fault' if fault else 'healthy','finite':True,'hidden_finite':True}],
                'hit':{'native':{'prepare_hits':1,'execute_hits':1,'fault_executions':int(fault),'api_version':2,'prepare_errors':0,'execution_errors':0}}} for rank in (0,1)]})
    return {'runs':runs}

class Gates(unittest.TestCase):
    def test_full_chain_candidate(self):self.assertEqual(review(fixture())['answer_anomaly_indices'],[0])
    def test_logits_only_not_enough(self):
        r=fixture()
        for run in r['runs']:run['correct']=[True]*8
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_environment_nan(self):
        r=fixture();r['runs'][0]['ranks'][0]['logits'][0]['finite']=False
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_truncated_answer(self):
        r=fixture();r['runs'][2]['outputs'][0]['finish_reason']='length'
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_missing_rank(self):
        r=fixture();r['runs'][2]['ranks'].pop()
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_false_native_claim(self):
        r=fixture();r['runs'][2]['ranks'][1]['hit']['native']['execute_hits']=0
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_recovery_drift(self):
        r=fixture();r['runs'][-1]['ranks'][0]['logits'][0]['sha256']='drift'
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_incomplete(self):self.assertFalse(review({'runs':[]})['msprobe_allowed'])
    def test_baseline_already_wrong(self):
        r=fixture();r['runs'][0]['correct'][0]=False
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_fault_not_repeatable(self):
        r=fixture();r['runs'][3]['ranks'][0]['logits'][0]['sha256']='other'
        self.assertFalse(review(r)['msprobe_allowed'])
    def test_missing_logits(self):
        r=fixture();r['runs'][2]['ranks'][0]['logits']=[]
        self.assertFalse(review(r)['msprobe_allowed'])

if __name__=='__main__':unittest.main()
