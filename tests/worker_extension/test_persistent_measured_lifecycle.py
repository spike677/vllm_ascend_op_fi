import unittest
from unittest.mock import Mock,patch
from test_persistent_product_host import PersistentHostTests,RecoveryDouble
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED
from demoncat.runtime.vllm_ascend.worker_extension.product_errors import ProductContractRefused


class StepProviderDouble(RecoveryDouble):
    def query(self,**kw):
        return dict(super().query(**kw),worker_boundary=dict(stopped=False,recovery_required=False))


class MeasuredPersistentTests(unittest.TestCase):
    setUp=PersistentHostTests.setUp
    worker=PersistentHostTests.worker
    client=PersistentHostTests.client
    def resolve(self,w,*a):return self.providers.setdefault(w,StepProviderDouble())

    def test_rejected_prepare_retry_preserves_owner_and_disk_receipts(self):
        import tempfile
        from dcatpfi_tools.reference_host.clients import ReferencePersistentClient,DiskReceiptClient
        for reference in (False,True):
            with tempfile.TemporaryDirectory() as root:
                c=self.client()
                if reference:
                    c=ReferencePersistentClient(c.executor,c.config,operator='trusted',ingress=self.gate,
                        run_canary=c.run_canary,canary_request=c.canary_request,
                        control_boundary=c.control_boundary,evidence_root=root)
                    c.attach()
                c.capabilities=Mock(return_value=[dict(recovery_protocol=MEASURED) for _ in range(2)])
                owner=c.identity.owner;old=c.clients
                with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities.NAMES',{'external.scale'}):
                    with patch.object(v2,'create_persistent_provider',side_effect=ValueError('MISSING_PERMIT')):
                        with self.assertRaisesRegex(ProductContractRefused,'ALL_RANK_PREPARE'):c.enable()
                    self.assertTrue(c.recovery['resources_zero'])
                    self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))
                    with patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
                        c.enable()
                        self.assertEqual(c.identity.owner,owner);self.assertIsNot(c.clients,old)
                        if reference:self.assertTrue(all(isinstance(x,DiskReceiptClient) for x in c.clients))
                        self.assertTrue(c.disable()['recovery']['restored']);c.detach()

    def test_rollback_retry_refuses_unproven_release_or_changed_workers(self):
        for kind in ('resources','receipt','owned','worker'):
            c=self.client()
            with patch.object(v2,'create_persistent_provider',side_effect=ValueError('MISSING_PERMIT')):
                with self.assertRaisesRegex(ProductContractRefused,'ALL_RANK_PREPARE'):c.enable()
            old=c.clients
            if kind=='resources':c.recovery['resources_zero']=False
            elif kind=='receipt':c.cleanup_evidence['enable_rollback']=[]
            elif kind=='owned':c.clients[0]._uncertain=True
            else:c.host.discover_workers=Mock(return_value=[])
            with self.assertRaisesRegex(RuntimeError,'PREVIOUS_CYCLE|WORKER_IDENTITY_CHANGED'):c.enable()
            self.assertIs(c.clients,old)

    def test_no_automatic_requests_but_real_restore_still_required(self):
        c=self.client();c.run_canary=Mock(side_effect=AssertionError('No automatic requests'))
        c.capabilities=Mock(return_value=[dict(recovery_protocol=MEASURED) for _ in range(2)])
        with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities.NAMES',{'external.scale'}), \
             patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            c.enable()
            result=c.disable();c.detach()
        c.run_canary.assert_not_called()
        self.assertTrue(result['recovery']['restored'])
        self.assertIsNone(result['recovery']['canary_exact'])
        self.assertTrue(result['recovery']['measurement_required_for_registration'])

    def test_different_rank_protocols_reject_before_provider_or_requests(self):
        c=self.client();c.run_canary=Mock()
        c.capabilities=Mock(return_value=[dict(recovery_protocol=MEASURED),{}])
        with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities.NAMES',{'external.scale'}), \
             patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
            with self.assertRaisesRegex(ValueError,'RANK_MISMATCH'):c.enable()
        c.run_canary.assert_not_called();self.assertEqual(self.providers,{})

    failure_client=PersistentHostTests.failure_client

    def test_host_measured_failure_restores_both_ranks_without_canary(self):
        for broken in (False,True):
            c=self.failure_client();c.run_canary=Mock(side_effect=AssertionError('No automatic requests'))
            c.capabilities=Mock(return_value=[dict(recovery_protocol=MEASURED) for _ in range(2)])
            with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities.NAMES',{'external.scale'}), patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
                c.enable()
                self.providers[self.workers[1]].broken_restore=broken
                with c.request({'tokens':4}):
                    state=self.fail_states[1];state.begin_write('real-write');state.complete_write('real-write')
                    state.fail(ValueError('proof missing after consumer'),'operator_post',resumable=True)
                result=c.status()
                self.assertEqual([r['classification'] for r in result['model_failure']['ranks']],['C','C'] if broken else ['B','B'])
                self.assertEqual(c.readiness()['ready'],not broken)
                c.run_canary.assert_not_called()
                if broken:
                    with self.assertRaisesRegex(RuntimeError,'INFERENCE_REFUSED'):
                        with c.request({'tokens':4}):self.fail('blocked before submit')
                else:
                    self.assertTrue(c.recovery['restored']);self.assertIsNone(c.recovery['canary_exact'])
                    self.assertTrue(c.recovery['measurement_required_for_registration'])
                    with c.request({'tokens':4}):pass

    def test_measured_settlement_cannot_accept_missing_or_mismatched_rank(self):
        from fault_injection.failure_boundary import BoundaryState
        from demoncat.runtime.vllm_ascend.worker_extension.persistent_failure import settle_measured
        for kind in ('missing','owner','bytes','resources'):
            states=[BoundaryState('owner',1,r,writes_accounted=True) for r in range(2)]
            states[1].begin_write('w');states[1].complete_write('w')
            states[1].fail(ValueError('after consumer'),'post',resumable=True)
            proof=[dict(rank=r,owner='owner',generation=1,drained=True,bytes_restored=True,resources_zero=True,canary_exact=None) for r in range(2)]
            if kind=='missing':proof.pop()
            elif kind=='owner':proof[1]['owner']='other'
            elif kind=='bytes':proof[1]['bytes_restored']=False
            else:proof[1]['resources_zero']=False
            result=settle_measured(states,lambda _:proof,expected_identities={r:('owner',1) for r in range(2)})
            self.assertEqual([r['classification'] for r in result],['C','C'])
