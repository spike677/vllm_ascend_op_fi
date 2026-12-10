import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from p3_batch_diagnostic import run, snapshot


class BatchDiagnosticTests(unittest.TestCase):
    def execute(self, rounds, reply, *, warmup=False, **options):
        saved = {}; calls = []
        def request(*args, **kwargs):
            calls.append(kwargs)
            if isinstance(reply, Exception):
                raise reply
            return reply
        w = types.SimpleNamespace(save=lambda n, v: saved.__setitem__(n, v),
            request=request)
        m = types.SimpleNamespace(rpc=lambda *a, **kw: [])
        q = types.SimpleNamespace(generate=lambda *a: rounds.pop(0))
        foundation = types.ModuleType('contract_foundation_window')
        foundation.zero = lambda rows: None
        with tempfile.TemporaryDirectory() as d, patch.dict('sys.modules', {'contract_foundation_window': foundation}):
            try:
                run(w, m, q, {'quant.batch_scale_crowding': {'requests': [{'prompt': ['p'] * 8}]}},
                    lambda *a, **kw: None, Path(d), warmup=warmup, **options)
            except AssertionError as e:
                return saved, calls, str(e)
        return saved, calls, None

    def test_no_injection_after_unstable_baselines(self):
        saved, calls, error = self.execute([[1], [2], [1]], {})
        self.assertEqual(error, 'BATCH_NO_INJECTION_OUTPUT_VARIES')
        self.assertFalse(calls)
        self.assertFalse(saved['batch-diagnostic/no-injection-review.json']['all_equal'])

    def test_fixed_warmup_not_adaptive_retry(self):
        saved, calls, error = self.execute([[0], [1], [2], [2]], {}, warmup=True)
        self.assertEqual(error, 'BATCH_NO_INJECTION_OUTPUT_VARIES')
        self.assertFalse(calls)
        self.assertEqual(saved['batch-diagnostic/plan.json']['warmup_runs'], 1)
        self.assertFalse(saved['batch-diagnostic/plan.json']['adaptive_retries'])

    def test_failed_clean_retains_evidence_and_no_new_request(self):
        saved, calls, error = self.execute([[1], [1], [1]], {'recovery_required': True})
        self.assertEqual(error, 'BATCH_DIAGNOSTIC_RECOVERY_UNPROVEN')
        self.assertEqual(len(calls), 1)
        self.assertIn('batch-diagnostic/after-trial-audit.json', saved)
        self.assertIn('batch-diagnostic/after-trial-evidence.json', saved)

    def test_success_does_not_override_prior_failure(self):
        saved, calls, error = self.execute([[1], [1], [1]], {'exit_code': 0})
        self.assertIsNone(error)
        self.assertFalse(saved['batch-diagnostic/conclusion.json']['previous_failure_overridden'])

    def test_transport_failure_keeps_first_error_and_still_captures(self):
        saved, calls, error = self.execute([[1], [1], [1]], AssertionError('TRANSPORT_FAILED'))
        self.assertEqual(error, 'TRANSPORT_FAILED')
        self.assertEqual(len(calls), 1)
        self.assertIn('batch-diagnostic/after-trial-evidence.json', saved)

    def test_full_profile_control_never_injects_even_when_baselines_drift(self):
        for rounds in ([[0],[7],[1],[2],[2]], [[0],[7],[2],[2],[2]]):
            expected='NO_INJECTION_DRIFT' if rounds[2]!=rounds[3] else 'NO_INJECTION_STABLE'
            saved,calls,error=self.execute(rounds,AssertionError('MUST_NOT_INJECT'),warmup=True,
                baseline_only=True,text_between={'prompt':'text'})
            self.assertIsNone(error);self.assertFalse(calls)
            self.assertEqual(saved['batch-diagnostic/conclusion.json']['status'],expected)
            self.assertIn('batch-diagnostic/interleaved-text-audit.json',saved)

    def test_rpc_failure_does_not_skip_other_snapshots(self):
        saved = {}
        def rpc(action, payload):
            if action == 'status':
                raise RuntimeError('unavailable')
            return [action]
        result = snapshot(types.SimpleNamespace(save=lambda n, v: saved.__setitem__(n, v)), rpc, 'failure')
        self.assertFalse(result['status']['saved'])
        self.assertTrue(result['evidence']['saved'])


if __name__ == '__main__':
    unittest.main()
