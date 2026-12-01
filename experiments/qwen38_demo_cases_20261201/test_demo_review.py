import copy,unittest
from review_demo import review


def fixture():
    tensor=dict(sha256='a',nan=0,positive_inf=0,negative_inf=0)
    row=dict(ranks=[dict(rank=r,steps=[dict(hidden=copy.deepcopy(tensor),logits=copy.deepcopy(tensor))]) for r in (0,1)],
             outputs=[dict(choices=[dict(text='x',logprobs=dict(tokens=['token_id:1']))])])
    counts=dict(observed=1,eligible=1,attempted=1,applied=1,changed=1,consumed=1,restored=1,failed=0)
    scopes=[dict(owner='scope'+str(i),cleanup=[dict(rank=r,counts=counts.copy(),resources_zero=True) for r in (0,1)]) for i in (0,1)]
    return dict(status='COMPLETED_PENDING_REVIEW',mode='RESEARCH_DIRECT_EXISTING_SITE_NOT_PRODUCT',case='under4',
        engine_client_type='vllm.v1.engine.core_client.InprocClient',scopes=scopes,
        runs=[dict(copy.deepcopy(row),stage=s) for s in ('baseline','baseline_repeat','fault','fault_repeat','off','health')])


class Gates(unittest.TestCase):
    def test_structural_pass_does_not_grant_semantic_capture(self):
        result=review(fixture());self.assertTrue(result['structural_passed']);self.assertFalse(result['qualified_for_capture'])
    def test_missing_new_change_is_recorded_not_hidden(self):
        data=fixture();data['scopes'][0]['cleanup'][0]['counts']['changed']=0
        self.assertIn('COVERAGE_STRICT_EQUALITY_FAILED',review(data)['issues'])
    def test_nan_under4_rejected(self):
        data=fixture();data['runs'][2]['ranks'][0]['steps'][0]['logits']['nan']=1
        self.assertIn('UNDER4_NONFINITE',review(data)['issues'])
    def test_restore_drift_rejected(self):
        data=fixture();data['runs'][-1]['ranks'][1]['steps'][0]['hidden']['sha256']='different'
        self.assertIn('FULL_HASH_DIFFER_health',review(data)['issues'])


if __name__=='__main__':unittest.main()
