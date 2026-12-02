"""Exercise the real trusted HTTP boundary, not a mocked HTTP status."""
import unittest
from unittest.mock import patch

import test_persistent_product_host as fixture
from forced_quarantine_check import ingress
from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply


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


if __name__ == '__main__':
    unittest.main()
