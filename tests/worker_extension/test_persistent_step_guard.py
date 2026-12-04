import concurrent.futures,threading,unittest
from copy import deepcopy
from unittest.mock import Mock
from demoncat.runtime.vllm_ascend.worker_extension.persistent_step_guard import PersistentStepGuard

class Group:
    def __init__(self):
        self.barrier=threading.Barrier(2);self.rows={};self.calls=0
    def exchange(self,row):
        self.rows[row['rank']]=deepcopy(row);self.barrier.wait(2)
        result=deepcopy(list(self.rows.values()));self.barrier.wait(2)
        if row['rank']==0:self.calls+=1
        self.barrier.wait(2);return result

class PersistentBoundaryTests(unittest.TestCase):
    def test_first_observation_requires_pinned_group_and_after_first_refuses(self):
        guards,states,data,restores=self.setup_group()
        for g in guards:
            def observe(guard=g):
                if guard.identities is None:raise ValueError('GROUP_NOT_YET_PROVEN')
                return dict(snapshot_bytes=0,failure=None)
            g.observe=observe
        self.assertEqual(self.together(guards,'before',['r']),[True,True])
        for g,r in zip(guards,restores):
            self.assertEqual(sorted(g.identities),[0,1]);r.assert_not_called()
        fresh,*_=self.setup_group()
        for g in fresh:
            with self.assertRaisesRegex(ValueError,'FIRST_BOUNDARY'):g.boundary('after',['r'])

    def setup_group(self,fail_rank=None,restore_bad_rank=None):
        group=Group();states=[dict(snapshot_bytes=100,failure=None) for _ in range(2)]
        data=[[7],[7]];original=[[1],[1]];guards=[];restores=[]
        for rank in (0,1):
            def restore(r=rank):
                if r==restore_bad_rank:raise RuntimeError('EXISTING_CLEAN_FAILED')
                data[r][:]=original[r]
                return dict(drained=True,bytes_restored=data[r]==original[r],resources_zero=True)
            recover=Mock(side_effect=restore);restores.append(recover)
            guards.append(PersistentStepGuard(rank=rank,ranks=[0,1],owner='owner',generation=3,
                exchange=group.exchange,recover=recover,observe=lambda r=rank:states[r]))
        if fail_rank is not None:states[fail_rank]['failure']='AFTER_REAL_RESULT_PROOF_MISSING'
        return guards,states,data,restores
    def together(self,guards,phase,ids):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(g.boundary,phase,ids) for g in guards]
            result=[]
            for job in jobs:
                try:result.append(job.result(timeout=5))
                except Exception as exc:result.append(exc)
        return result
    def test_one_rank_failure_restores_both_without_hang_or_operator_replay(self):
        guards,states,data,restores=self.setup_group()
        self.assertEqual(self.together(guards,'before',['r']),[True,True])
        states[1]['failure']='PROOF_MISSING_AFTER_RESULT'
        self.assertEqual(self.together(guards,'after',['r']),[False,False])
        self.assertEqual(data,[[1],[1]])
        for g,restore in zip(guards,restores):
            restore.assert_called_once();self.assertFalse(g.snapshot()['recovery_required'])
            self.assertEqual(g.snapshot()['affected_request_ids'],['r'])
        self.assertEqual(self.together(guards,'before',['next']),[False,False])
        self.assertEqual(data,[[1],[1]])
    def test_prewrite_postwrite_consumer_and_cancellation_triggers_keep_first_error(self):
        for failure in ('BEFORE_WRITE','AFTER_WRITE_BEFORE_CONSUMER','CONSUMER_PROOF_MISSING','REQUEST_CANCELLED'):
            guards,states,data,restores=self.setup_group()
            states[0]['failure']=failure
            self.assertEqual(self.together(guards,'before',[]),[False,False])
            self.assertEqual(data,[[1],[1]])
            for g in guards:self.assertIn(failure,g.snapshot()['failure'])
            states[0]['failure']='SECOND_FAILURE'
            self.assertEqual(self.together(guards,'before',['new']),[False,False])
            for g in guards:self.assertIn(failure,g.snapshot()['failure'])
    def test_restore_failure_quarantines_both_and_preserves_affected_ids(self):
        guards,states,data,restores=self.setup_group(restore_bad_rank=1)
        self.assertEqual(self.together(guards,'before',['r']),[True,True]);states[1]['failure']='MISSING'
        result=self.together(guards,'after',['r'])
        self.assertTrue(all(isinstance(x,RuntimeError) for x in result));self.assertEqual(data,[[1],[7]])
        for g in guards:
            self.assertTrue(g.snapshot()['recovery_required'])
            with self.assertRaisesRegex(RuntimeError,'INFERENCE_REFUSED'):g.boundary('before',['new'])
    def test_multiple_requests_stop_writes_and_restore_before_forward(self):
        guards,states,data,restores=self.setup_group()
        self.assertEqual(self.together(guards,'before',['a','b']),[False,False])
        self.assertEqual(data,[[1],[1]])
        for g in guards:
            self.assertEqual([r['request_id'] for r in g.snapshot()['skipped_requests']],['a','b'])
            self.assertIn('MULTI_REQUEST',g.snapshot()['stop_reason'])
            self.assertIsNone(g.snapshot()['failure'])
    def test_budget_uses_worker_state_without_host_poll(self):
        guards,states,data,restores=self.setup_group();states[1]['snapshot_bytes']=16*1024*1024
        self.assertEqual(self.together(guards,'before',['r']),[False,False])
        for g in guards:self.assertIn('BUDGET',g.snapshot()['stop_reason'])
    def test_missing_rank_and_identity_drift_refuse_without_claiming_restore(self):
        for modify in (lambda rows:rows[:1],lambda rows:[rows[0],dict(rows[1],generation=9)]):
            recover=Mock();g=PersistentStepGuard(rank=0,ranks=[0,1],owner='o',generation=1,
                exchange=lambda row:[row,dict(row,rank=1)],recover=recover,
                observe=lambda:dict(snapshot_bytes=1,failure=None))
            g.boundary('before',['r'])
            g.exchange=lambda row:modify([row,dict(row,rank=1)])
            with self.assertRaisesRegex(RuntimeError,'RANK_IDENTITY'):g.boundary('after',['r'])
            self.assertTrue(g.snapshot()['recovery_required']);recover.assert_not_called()

    def test_distinct_rank_native_scopes_are_pinned_not_equalized(self):
        guards,states,data,restores=self.setup_group()
        guards[1].owner='rank1-native-owner';guards[1].generation=17
        self.assertEqual(self.together(guards,'before',['r']),[True,True])
        states[1]['failure']='PROOF_MISSING'
        self.assertEqual(self.together(guards,'after',['r']),[False,False])
        self.assertEqual(data,[[1],[1]])
