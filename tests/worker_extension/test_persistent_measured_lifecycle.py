import unittest
from unittest.mock import Mock,patch
from test_persistent_product_host import PersistentHostTests,RecoveryDouble
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED


class StepProviderDouble(RecoveryDouble):
    def query(self,**kw):
        return dict(super().query(**kw),worker_boundary=dict(stopped=False,recovery_required=False))


class MeasuredPersistentTests(unittest.TestCase):
    setUp=PersistentHostTests.setUp
    worker=PersistentHostTests.worker
    client=PersistentHostTests.client
    def resolve(self,w,*a):return self.providers.setdefault(w,StepProviderDouble())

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

    def test_worker_restoration_still_releases_runtime_on_first_clean(self):
        for query_first in (False,True):
            c=self.client();c.run_canary=Mock(side_effect=AssertionError('No automatic requests'))
            c.capabilities=Mock(return_value=[dict(recovery_protocol=MEASURED) for _ in range(2)])
            with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities.NAMES',{'external.scale'}), \
                 patch.object(v2,'create_persistent_provider',side_effect=self.resolve):
                c.enable()
                for worker in self.workers:
                    lease=worker._demoncat_worker_fault_runtime._leases[c.config.mechanism]
                    lease.provider.dispatch('clean',{},owner=lease.native_owner,generation=lease.generation)
                with patch('demoncat.runtime.vllm_ascend.worker_extension.persistent_worker_status.settlement',
                           return_value=dict(item_status='FAILED',classification='B',recovery_required=False)):
                    if query_first:c.status()
                    result=c.disable();c.detach()
                self.assertTrue(result['recovery']['restored'])
                self.assertEqual(result['model_failure']['classification'],'B')
                self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))
                c.run_canary.assert_not_called()
