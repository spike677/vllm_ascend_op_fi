import unittest
from types import SimpleNamespace
from fault_injection.failure_boundary import BoundaryState
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance
from demoncat.runtime.vllm_ascend.worker_extension.model_failure import after_real_result
from forced_model_failure import control


class Regions:
    def __init__(self):self.reads=0
    def consumed(self, name):self.reads+=1;return name
    def write_after_producer(self,name):raise AssertionError('prewrite refusal must precede any region write')


class ForcedFailure(unittest.TestCase):
    def test_forced_recovery_only_merges_into_existing_text_window(self):
        from launcher import run_command
        from forced_recovery_check import selected_cases
        command=run_command('full_text',['external.row24_exponential_noise'],'external.row2_faulty_requant')
        self.assertEqual(command[-2:],['--run-only','external.row24_exponential_noise'])
        self.assertEqual(command[command.index('--forced-recovery-before')+1],'external.row2_faulty_requant')
        both=run_command('full_text',['external.row24_exponential_noise'],'both_persistent')
        self.assertIn('both_persistent',both)
        self.assertEqual(selected_cases('both_persistent'),('external.row2_faulty_requant','external.row14_int8_token_post'))
        self.assertEqual(selected_cases(None),())
        with self.assertRaisesRegex(ValueError,'NOT_REVIEWED'):selected_cases('unknown')
        for case,name in [('cross_text','external.row2_faulty_requant'),('full_batch','external.row2_faulty_requant'),('full_text','unknown')]:
            with self.assertRaisesRegex(ValueError,'EXISTING_TEXT_WINDOW'):run_command(case,None,name)

    def test_next_item_requires_three_cycles_same_workers_and_original_sha(self):
        import hashlib,json,tempfile
        from pathlib import Path
        from copy import deepcopy
        from forced_recovery_check import finish
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'effect.json';out=Path(td)/'forced.json'
            pending=dict(status='B_RECOVERY_PASSED_NEXT_PLANNED_THREE_CYCLES_REQUIRED',workers=[dict(rank=0,pid=8),dict(rank=1,pid=9)])
            scopes=[dict(owner=o,worker_identity=pending['workers']) for o in ('A','B','B')]
            raw=json.dumps(dict(scopes=scopes[:2],reopen_scope=scopes[2],consistency_review=dict(status='PASSED'))).encode();path.write_bytes(raw)
            item=dict(mechanism='next',status='ITEM_CLOSED',worker_group=pending['workers'],effect=dict(raw=dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest())))
            changed=deepcopy(item);changed['worker_group'][1]['pid']=10
            with self.assertRaisesRegex(ValueError,'WORKERS_CHANGED'):finish(deepcopy(pending),changed,out)
            finish(deepcopy(pending),item,out)
            self.assertEqual(json.loads(out.read_text())['status'],'B_RECOVERY_AND_NEXT_PLANNED_THREE_CYCLES_PASSED')
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):finish(deepcopy(pending),item,out)
            failed=deepcopy(pending);finish(failed,dict(mechanism='next',status='FAILED_SAFE_TO_CONTINUE'),out)
            self.assertEqual(failed['status'],'B_RECOVERED_NEXT_ITEM_NOT_PASSED')

    def test_next_item_rejects_missing_reopen_wrong_owner_and_hidden_worker_change(self):
        import hashlib,json,tempfile
        from pathlib import Path
        from copy import deepcopy
        from forced_recovery_check import finish
        workers=[dict(rank=0,pid=8),dict(rank=1,pid=9)]
        pending=dict(status='B_RECOVERY_PASSED_NEXT_PLANNED_THREE_CYCLES_REQUIRED',workers=workers)
        base=dict(scopes=[dict(owner=o,worker_identity=workers) for o in ('A','B')],
                  reopen_scope=dict(owner='B',worker_identity=workers),consistency_review=dict(status='PASSED'))
        for defect,code in [('no_reopen','THREE_CYCLES'),('owner','A_B_B'),('worker','WORKERS_CHANGED')]:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as td:
                value=deepcopy(base)
                if defect=='no_reopen':value.pop('reopen_scope')
                if defect=='owner':value['reopen_scope']['owner']='C'
                if defect=='worker':value['reopen_scope']['worker_identity']=[dict(rank=0,pid=10),dict(rank=1,pid=11)]
                path=Path(td)/'effect.json';path.write_text(json.dumps(value))
                item=dict(mechanism='next',status='ITEM_CLOSED',worker_group=workers,
                    effect=dict(raw=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
                with self.assertRaisesRegex(ValueError,code):finish(deepcopy(pending),item,Path(td)/'out.json')

    def worker(self, rank=1):
        worker=SimpleNamespace(rank=rank,model_runner=SimpleNamespace(model=object()))
        authority=configure_deployment_acceptance(worker,source='BLUE_COMBINATION',authorize_operator=lambda p,a:True)
        worker._dcat_suite_test_authority=authority
        state=BoundaryState('native-owner',2,rank,writes_accounted=True)
        provider=SimpleNamespace(regions=Regions(),_model_failure_state=state)
        lease=SimpleNamespace(provider=provider,native_owner=state.owner,generation=2,phase='ATTEMPTED')
        worker._demoncat_worker_fault_runtime=SimpleNamespace(_leases={'external.row2_faulty_requant':lease})
        return worker,provider,state

    def test_one_rank_after_real_consumer_only_and_owned_cleanup(self):
        for rank in (0,1):
            worker,provider,state=self.worker(rank)
            control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
            with state.active(),after_real_result():provider.regions.consumed('w')
            provider.regions.consumed('w')
            result=control(worker,'remove',{})
            self.assertEqual(provider.regions.reads,2)
            self.assertEqual(result['fired'],rank==1)
            self.assertNotIn('consumed',vars(provider.regions))
            self.assertEqual(state.first_failure is not None,rank==1)

    def test_product_authority_without_suite_binding_cannot_arm(self):
        worker,provider,state=self.worker();del worker._dcat_suite_test_authority
        with self.assertRaisesRegex(PermissionError,'TEST_AUTHORITY'):
            control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
        self.assertNotIn('consumed',vars(provider.regions))

    def test_prewrite_only_row14_and_empty_ledger(self):
        worker,provider,state=self.worker()
        lease=worker._demoncat_worker_fault_runtime._leases.pop('external.row2_faulty_requant')
        worker._demoncat_worker_fault_runtime._leases['external.row14_int8_token_post']=lease
        control(worker,'arm',dict(mechanism='external.row14_int8_token_post',ranks=[0,1],point='before_kv_write'))
        with state.active(),after_real_result('kv_writer_post'):
            provider.regions.write_after_producer('k')
        evidence=control(worker,'remove',{})
        self.assertTrue(evidence['fired']);self.assertFalse(evidence['region_write_started'])
        self.assertEqual(state.writes,{});self.assertEqual(state.classification,'A')
        self.assertNotIn('write_after_producer',vars(provider.regions))
        worker,provider,state=self.worker()
        lease=worker._demoncat_worker_fault_runtime._leases.pop('external.row2_faulty_requant')
        worker._demoncat_worker_fault_runtime._leases['external.row14_int8_token_post']=lease
        state.begin_write('already-submitted')
        with self.assertRaisesRegex(ValueError,'UNWRITTEN_LEDGER_REQUIRED'):
            control(worker,'arm',dict(mechanism='external.row14_int8_token_post',ranks=[0,1],point='before_kv_write'))

    def test_weight_prewrite_is_not_invented_after_enable_already_wrote(self):
        worker,provider,state=self.worker()
        with self.assertRaisesRegex(ValueError,'POINT_NOT_REVIEWED'):
            control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[0,1],point='before_kv_write'))

    def test_foreign_wrapper_is_not_removed(self):
        worker,provider,state=self.worker()
        control(worker,'arm',dict(mechanism='external.row2_faulty_requant',ranks=[1]))
        provider.regions.consumed=lambda name:None
        with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):control(worker,'remove',{})
