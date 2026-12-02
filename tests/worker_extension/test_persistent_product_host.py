import unittest
from unittest.mock import patch
import test_external_persistent_runtime as runtime_fixture
from test_core_host import ExistingExecutor
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2
from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress,IngressRefused
from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient


class RecoveryDouble(runtime_fixture.PersistentDouble):
    def query(self,**kw):
        state=super().query(**kw)
        return dict(state,owned_hooks=int(state['registered']),replay_pending=False,
                    recovery=dict(bytes_restored=state['leases']==0,
                                  resources_zero=state['leases']==0 and not state['registered']))


class PersistentHostTests(unittest.TestCase):
    setUp=runtime_fixture.PersistentRuntimeTests.setUp
    worker=runtime_fixture.PersistentRuntimeTests.worker
    def resolve(self,w,*a):return self.providers.setdefault(w,RecoveryDouble())
    def client(self,size=2):
        self.workers=[];self.providers={};self.canary_drift=False
        for rank in range(size):self.worker(rank)
        self.gate=PersistentIngress(validate_request=lambda r:None if r.get('tokens')==4 else 'TOKEN_RANGE',
            drain_backend=lambda **kw:dict(inflight=0,pending_submissions=0,aborts_completed=True))
        def boundary(owner,snapshot):
            self.assertFalse(snapshot['accepting']);self.assertTrue(snapshot['backend_drained'])
            return [dict(rank=r,owner=owner,inflight=0,device_readers_complete=True) for r in range(size)]
        def canary():
            self.assertFalse(self.gate.snapshot()['accepting'])
            self.assertEqual(self.gate.snapshot()['inflight'],1)
            return [dict(rank=r,all_finite=True,output={'hidden':'b' if self.canary_drift else 'a'}) for r in range(size)]
        c=PersistentProductClient(ExistingExecutor(self.workers),v2.PersistentFaultConfig('external','scale'),
            operator='trusted',ingress=self.gate,run_canary=canary,canary_request={'tokens':4},control_boundary=boundary)
        c.attach();return c

    def test_public_facade_two_owners_one_and_two_ranks(self):
        for size in (1,2):
            c=self.client(size)
            with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
                for owner in range(2):
                    if owner:
                        c=PersistentProductClient(c.executor,c.config,operator='trusted',ingress=self.gate,
                            run_canary=c.run_canary,canary_request=c.canary_request,control_boundary=c.control_boundary)
                        c.attach()
                    c.enable()
                    with self.gate.request({'tokens':4}):pass
                    self.assertTrue(c.status()['enabled'])
                    with self.assertRaisesRegex(IngressRefused,'TOKEN_RANGE'):
                        with self.gate.request({'tokens':5}):self.fail()
                    self.assertTrue(c.disable()['recovery']['restored'])
                    self.assertFalse(self.gate.snapshot()['accepting'])
                    c.detach();self.assertTrue(self.gate.snapshot()['accepting'])
                    self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))
                    self.providers={}

    def test_partial_enable_rollback_all_ranks_and_gate_reopens_only_after_cleanup(self):
        c=self.client();bad=self.resolve(self.workers[1])
        def fail():raise RuntimeError('commit failure')
        bad.callbacks['enable']=fail
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            with self.assertRaisesRegex(RuntimeError,'ALL_RANK_ENABLE'):c.enable()
        self.assertTrue(self.gate.snapshot()['accepting'])
        self.assertTrue(c.recovery['resources_zero']);self.assertFalse(c.recovery['restored'])
        self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))

    def test_failed_rollback_keeps_ingress_closed_and_ownership(self):
        c=self.client();bad=self.resolve(self.workers[1]);bad.broken_restore=True
        def fail():raise RuntimeError('commit failure')
        bad.callbacks['enable']=fail
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            with self.assertRaisesRegex(RuntimeError,'RECOVERY_REQUIRED'):c.enable()
        self.assertFalse(self.gate.snapshot()['accepting'])
        self.assertTrue(self.workers[1]._demoncat_worker_fault_runtime._leases)

    def test_canary_mismatch_does_not_release_exclusive_boundary(self):
        c=self.client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();self.canary_drift=True
            with self.assertRaisesRegex(RuntimeError,'RECOVERY_NOT_PROVEN'):c.disable()
        self.assertFalse(c.recovery['canary_exact']);self.assertFalse(self.gate.snapshot()['accepting'])
        with self.assertRaisesRegex(RuntimeError,'CONFIRMED_RECOVERY'):c.detach()

    def test_missing_rank_drain_cannot_enable(self):
        c=self.client();c.control_boundary=lambda *a:[]
        with self.assertRaisesRegex(RuntimeError,'DRAIN_UNPROVEN'):c.enable()
        self.assertFalse(self.gate.snapshot()['accepting'])
        self.assertFalse(self.providers)

    def failure_client(self):
        from fault_injection.failure_boundary import BoundaryState
        c=self.client();self.fail_states={}
        for rank,worker in enumerate(self.workers):
            provider=self.resolve(worker);original=provider.query
            def query(*,owner,generation,_rank=rank,_original=original):
                state=self.fail_states.setdefault(_rank,BoundaryState(owner,generation,_rank,writes_accounted=True))
                return dict(_original(owner=owner,generation=generation),owner=owner,generation=generation,
                            model_failure=state.snapshot())
            provider.query=query
        return c

    def test_one_rank_failure_standard_recovery_returns_B_and_reopens_ingress(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();state=self.fail_states[1]
            state.begin_write('w');state.complete_write('w')
            state.fail(ValueError('consumer evidence missing'),'operator_post',resumable=True)
            result=c.status()
        self.assertFalse(result['enabled']);self.assertFalse(c.bound)
        self.assertEqual([r['classification'] for r in result['model_failure']['ranks']],['B','B'])
        self.assertTrue(result['readiness']['ready'])
        self.assertEqual(result['model_failure']['item_status'],'FAILED')
        self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))

    def test_request_boundary_recovers_after_request_token_is_released(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            with c.request({'tokens':4}):
                self.assertEqual(c.ingress.snapshot()['inflight'],1)
                state=self.fail_states[1];state.begin_write('w');state.complete_write('w')
                state.fail(ValueError('after real consumer'),'operator_post',resumable=True)
            self.assertFalse(c.enabled)
            self.assertEqual([r['classification'] for r in c.model_failure['ranks']],['B','B'])
            self.assertTrue(c.readiness()['ready'])
            with c.request({'tokens':4}):self.assertEqual(c.ingress.snapshot()['inflight'],1)

    def test_request_boundary_quarantines_C_before_next_submission(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            with c.request({'tokens':4}):
                self.fail_states[1].fail(ValueError('no safe return'),'collective',resumable=False)
            self.assertEqual(c.readiness()['http_status'],503)
            with self.assertRaisesRegex(RuntimeError,'INFERENCE_REFUSED'):
                with c.request({'tokens':4}):self.fail('backend must not be called')

    def test_request_exception_is_not_masked_by_control_failure(self):
        c=self.client()
        with patch.object(c,'status',side_effect=[{},ValueError('control failed')]):
            with self.assertRaisesRegex(RuntimeError,'backend failed') as caught:
                with c.request({'tokens':4}):raise RuntimeError('backend failed')
        self.assertIn('control failed',caught.exception.__notes__[0])
        self.assertTrue(c.model_failure['recovery_required'])
        self.assertFalse(c.readiness()['ready'])

    def test_backend_disconnect_without_provider_error_cannot_admit_next_request(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            with self.assertRaisesRegex(ConnectionError,'lost response'):
                with c.request({'tokens':4}):raise ConnectionError('lost response')
            self.assertTrue(c.model_failure['recovery_required'])
            self.assertEqual(c.readiness()['http_status'],503)
            with self.assertRaisesRegex(RuntimeError,'INFERENCE_REFUSED'):
                with c.request({'tokens':4}):self.fail('unproven completion must block')

    def test_request_range_refusal_does_not_quarantine_healthy_service(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            with self.assertRaisesRegex(IngressRefused,'TOKEN_RANGE'):
                with c.request({'tokens':5}):self.fail('must refuse before dispatch')
            self.assertIsNone(c.model_failure)
            self.assertTrue(c.readiness()['ready'])
            with c.request({'tokens':4}):pass

    def test_previous_B_cannot_prove_a_later_disconnected_request_completed(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            with c.request({'tokens':4}):
                state=self.fail_states[1];state.begin_write('w');state.complete_write('w')
                state.fail(ValueError('old proof missing'),'operator_post',resumable=True)
            self.assertTrue(c.readiness()['ready'])
            with self.assertRaisesRegex(ConnectionError,'later disconnect'):
                with c.request({'tokens':4}):raise ConnectionError('later disconnect')
            self.assertTrue(c.model_failure['recovery_required'])
            self.assertEqual(c.readiness()['http_status'],503)

    def test_recovery_canary_failure_returns_C_and_blocks_requests_and_enable(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();self.canary_drift=True
            self.fail_states[0].fail(ValueError('proof missing'),'operator_post',resumable=True)
            result=c.disable()
            self.assertTrue(result['model_failure']['recovery_required'])
            self.assertEqual(result['readiness']['http_status'],503)
            self.canary_drift=False
            self.assertTrue(c.status()['model_failure']['recovery_required'])
            self.assertEqual(c.readiness()['http_status'],503)
            with self.assertRaisesRegex(RuntimeError,'ENABLE_REFUSED'):c.enable()
            with self.assertRaisesRegex(IngressRefused,'PAUSED'):
                with self.gate.request({'tokens':4}):self.fail('must not submit inference')

    def test_changed_rank_identity_is_C_and_cannot_release_ingress(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable();self.fail_states[1].owner='unrelated-owner'
            result=c.status()
        self.assertTrue(result['model_failure']['recovery_required'])
        self.assertIn('IDENTITY_MISMATCH',result['model_failure']['error'])
        self.assertFalse(c.readiness()['ready'])
        with self.assertRaisesRegex(RuntimeError,'INGRESS_REMAINS_CLOSED'):c.detach()

    def test_unresumable_boundary_stays_C_even_if_byte_restore_succeeds(self):
        c=self.failure_client()
        with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            self.fail_states[1].fail(ValueError('no safe model return'),'collective',resumable=False)
            result=c.status()
        self.assertTrue(c.recovery['restored'])
        self.assertEqual([r['classification'] for r in result['model_failure']['ranks']],['C','C'])
        self.assertFalse(result['readiness']['ready'])
        with self.assertRaisesRegex(RuntimeError,'INGRESS_REMAINS_CLOSED'):c.detach()


if __name__=='__main__':unittest.main()
