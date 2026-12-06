import copy,pathlib,sys,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'b3_full_20261205'))
from unittest.mock import patch
from v11_partial_review import NAME,partition,visual_target_failure
from v11_regression_review import common


class PartialReviewTests(unittest.TestCase):
    def fixture(self):
        names=[f'visual.blocks.{i}.{s}' for i in range(27) for s in ('attn.qkv','mlp.linear_fc1')]
        names += [f'healthy.{i}' for i in range(177)]
        shown={r:dict(value=dict(targets=[dict(name=n) for n in names])) for r in (0,1)}
        query={r:dict(ok=True,value=dict(failure='B3_REAL_QMM_PAIR_UNPROVEN',targets=[dict(name=n,applied=0 if i<54 else 16,consumed=0 if i<54 else 16,failed=32 if i<54 else 0) for i,n in enumerate(names)])) for r in (0,1)}
        clean={r:dict(ok=True,value=dict(restored=True)) for r in (0,1)}
        return shown,query,clean

    def test_known_refusal_proves_recovery_not_success(self):
        shown,query,clean=self.fixture()
        proof=visual_target_failure(shown,query,clean,[0,1])
        self.assertEqual([p['refused_targets'] for p in proof],[54,54])

    def test_missing_or_extra_failure_is_not_accepted(self):
        for change in ('other_guard','one_rank_not_restored','bad_target_applied','healthy_unconsumed','other_failed','duplicate_target'):
            with self.subTest(change=change):
                shown,query,clean=self.fixture();q=query[1]['value']
                if change=='other_guard':q['failure']='UNKNOWN'
                elif change=='one_rank_not_restored':clean[1]['value']['restored']=False
                elif change=='bad_target_applied':q['targets'][0]['applied']=1
                elif change=='healthy_unconsumed':q['targets'][-1]['consumed']=15
                elif change=='other_failed':q['targets'][-1]['failed']=1
                else:q['targets'][-1]['name']=q['targets'][-2]['name']
                with self.assertRaises(ValueError):visual_target_failure(shown,query,clean,[0,1])

    def test_all_planned_items_must_be_attempted(self):
        plan=dict(items=[dict(name=NAME),dict(name='normal')])
        queue=dict(items={NAME:dict(status='PAUSED'),'normal':dict(status='COMPLETE')})
        self.assertEqual(partition(plan,queue),({'normal'},{NAME}))
        for modified in ({NAME:dict(status='PAUSED')},{NAME:dict(status='COMPLETE'),'normal':dict(status='PAUSED')},{NAME:dict(status='PENDING'),'normal':dict(status='COMPLETE')}):
            with self.assertRaises(ValueError):partition(plan,dict(items=modified))

    def test_full_reviewer_still_rejects_partial_queue(self):
        w=pathlib.Path('/synthetic');plan=dict(output='data',items=[dict(name=NAME)])
        with patch('v11_regression_review.identity_context',return_value=(w,plan,{},{})),patch('v11_regression_review.load',return_value=dict(items={NAME:dict(status='PAUSED')})):
            with self.assertRaisesRegex(ValueError,'INCOMPLETE'):common(w,w)


if __name__=='__main__':unittest.main()
