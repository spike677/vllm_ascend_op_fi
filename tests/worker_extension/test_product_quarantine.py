import unittest
from unittest.mock import Mock

from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig


class Quarantine(unittest.TestCase):
    def client(self):
        client=ProductClient(Mock(),FaultConfig(18,'api_half'),profile='18.api_half',
            operator='trusted',run_canary=Mock(),drain=Mock())
        client.members=[dict(rank=0),dict(rank=1)]
        client.clients=[Mock(),Mock()]
        return client

    def test_submitted_error_retained_and_no_backend_resubmission_or_rpc(self):
        client=self.client();first=RuntimeError('rank1 model step failed')
        with self.assertRaises(RuntimeError) as caught:
            with client.request():raise first
        self.assertIs(caught.exception,first)
        self.assertEqual(client.readiness(),dict(ready=False,http_status=503,recovery_required=True))
        self.assertTrue(client.status()['recovery_required'])
        self.assertEqual([r['classification'] for r in client.status()['model_failure']['ranks']],['C','C'])
        with self.assertRaisesRegex(ValueError,'RECOVERY_REQUIRED'):
            with client.request():self.fail('quarantined backend was called')
        for action in (client.enable,client.disable,client.detach):
            with self.assertRaisesRegex(ValueError,'RECOVERY_REQUIRED'):action()
        client.executor.collective_rpc.assert_not_called()
        self.assertIsNone(client.failure_audit()['resources_zero'])
        client._quarantine(ValueError('later cleanup failed'),'cleanup')
        self.assertIn('rank1 model step failed',client.status()['model_failure']['error'])

    def test_observer_failure_raises_once_then_status_stays_structured(self):
        client=self.client();client.enabled=True
        client._collect_status=Mock(side_effect=RuntimeError('rank missing'))
        with self.assertRaisesRegex(RuntimeError,'rank missing'):client.status()
        self.assertTrue(client.status()['recovery_required'])
        self.assertTrue(client.failure_audit()['recovery_required'])
        self.assertEqual(client._collect_status.call_count,1)

    def test_failed_restore_never_reopens_ingress(self):
        client=self.client();client.bound=True
        client._disable=Mock(side_effect=RuntimeError('byte restore unproven'))
        with self.assertRaisesRegex(RuntimeError,'byte restore'):client.disable()
        self.assertEqual(client.readiness()['http_status'],503)
        with self.assertRaisesRegex(ValueError,'RECOVERY_REQUIRED'):client.disable()
        self.assertEqual(client._disable.call_count,1)

    def test_control_rejection_without_owned_state_does_not_quarantine(self):
        client=self.client();client._disable=Mock(side_effect=ValueError('not attached'))
        with self.assertRaisesRegex(ValueError,'not attached'):client.disable()
        self.assertTrue(client.readiness()['ready'])
        self.assertFalse(client.failure_audit()['recovery_required'])

    def test_healthy_request_is_not_a_new_worker_request_registration(self):
        client=self.client()
        with client.request():pass
        self.assertTrue(client.readiness()['ready'])
        self.assertFalse(client.requests)
        client.executor.collective_rpc.assert_not_called()

    def test_recovered_persistent_b_is_not_misreported_as_c(self):
        client=self.client();client.model_failure=dict(item_status='FAILED',recovery_required=False)
        self.assertFalse(client.failure_audit()['recovery_required'])
