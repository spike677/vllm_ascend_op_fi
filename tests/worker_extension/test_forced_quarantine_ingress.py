"""Exercise the real trusted HTTP boundary, not a mocked HTTP status."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import test_persistent_product_host as fixture
from forced_quarantine_check import ingress
from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig


class QuarantineIngressTests(unittest.TestCase):
    def setUp(self):
        self.case = fixture.PersistentHostTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_real_http_rejects_after_single_rank_recovery_proof_is_withheld(self):
        case = self.case
        client = case.failure_client()
        with patch.object(fixture.v2, 'create_persistent_provider', side_effect=case.resolve):
            client.enable()
            original = client.run_canary
            observed = []

            def withheld():
                observed.append(original())
                raise RuntimeError('FORCED_CANARY_PROOF_UNAVAILABLE_TEST_ONLY')

            client.run_canary = withheld

            def backend():
                state = case.fail_states[1]
                state.begin_write('actual-write'); state.complete_write('actual-write')
                state.fail(ValueError('consumer proof absent'), 'operator_post', resumable=True)
                return {'actual_result': 'unchanged'}

            with ingress(client, backend) as (request, calls):
                first = request('/infer', True)
                self.assertEqual(first, {'http_status': 200, 'body': {'actual_result': 'unchanged'}})
                self.assertEqual(len(observed), 1)
                self.assertEqual([r['classification'] for r in client.model_failure['ranks']], ['C', 'C'])
                self.assertEqual(request('/ready')['http_status'], 503)
                self.assertEqual(request('/infer', True)['http_status'], 503)
                self.assertEqual(len(calls), 1)
                self.assertEqual(product_control_reply(client.enable)['exit_code'], 4)
                self.assertTrue(client.status()['model_failure']['recovery_required'])

    def test_http_backend_disconnect_is_not_a_successful_request(self):
        case = self.case
        client = case.failure_client()
        with patch.object(fixture.v2, 'create_persistent_provider', side_effect=case.resolve):
            client.enable()
            def backend():
                raise ConnectionError('backend response lost')
            with ingress(client, backend) as (request, calls):
                self.assertEqual(request('/infer', True)['http_status'], 503)
                self.assertEqual(request('/ready')['http_status'], 503)
                self.assertEqual(request('/infer', True)['http_status'], 503)
                self.assertEqual(len(calls), 1)


class PublicQuarantineHTTP(unittest.TestCase):
    def test_actual_http_fallback_keeps_first_failure_and_never_submits_twice(self):
        from forced_public_quarantine import run
        client=ProductClient(Mock(),FaultConfig(18,'api_half'),profile='18.api_half',
            operator='trusted',run_canary=Mock(),drain=Mock())
        client.members=[dict(rank=0),dict(rank=1)]
        client.attach=Mock(return_value=dict(status='TEST_ATTACHED'))
        send=Mock(return_value=dict(actual_response='CPU_FIXTURE_NOT_NPU'))
        audit=lambda:[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
        with tempfile.TemporaryDirectory() as tmp:
            result=run(client,send,audit,Path(tmp)/'public-c.json',
                authority=[dict(rank=r,authorized=True,source='BLUE_COMBINATION') for r in (0,1)])
        self.assertEqual(result['status'],'PUBLIC_C_QUARANTINE_PASSED_SERVICE_MUST_END')
        self.assertEqual(send.call_count,1)
        self.assertEqual(result['backend_submissions'],1)
        self.assertIsNone(result['failure_audit']['resources_zero'])
        client.executor.collective_rpc.assert_not_called()

    def test_public_c_refuses_missing_or_nonblue_test_authority(self):
        from forced_public_quarantine import run
        for authority in ([],[dict(rank=0,authorized=True,source='BLUE_COMBINATION')],
                [dict(rank=r,authorized=True,source='YELLOW_DEDICATED_INSTANCE') for r in (0,1)]):
            send=Mock()
            with self.assertRaisesRegex(PermissionError,'TEST_AUTHORITY'):
                run(None,send,None,None,authority=authority)
            send.assert_not_called()


if __name__ == '__main__':
    unittest.main()
