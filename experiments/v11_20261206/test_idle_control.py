import unittest
from types import SimpleNamespace
import torch
from test_runner_adapters import make, PreparedRunner, BatchRunner


class IdleControlTests(unittest.TestCase):
    def invoke(self, r):
        scheduler = SimpleNamespace(num_scheduled_tokens={'x': 1})
        out = r.runner.execute_model(scheduler)
        if isinstance(r.runner, PreparedRunner):
            out = r.runner.sample_tokens()
        return out

    def test_idle_and_active_and_restored(self):
        for runner in (PreparedRunner, BatchRunner):
            for mode in ('daily', 'acceptance'):
                with self.subTest(runner=runner, mode=mode):
                    seen = []
                    r = make(runner(), mode=mode, exchange=lambda x: seen.append(x) or [x])
                    before = self.invoke(r)
                    self.assertEqual(seen, [])
                    self.assertFalse(r.logits)
                    r.enable('b3.row18.norm_output', 'owner', 1)
                    seen.clear()
                    self.invoke(r)
                    self.assertEqual(len(seen), 7 if runner is PreparedRunner else 2)
                    r.clean('owner', 1)
                    seen.clear()
                    after = self.invoke(r)
                    self.assertEqual(seen, [])
                    self.assertTrue(torch.equal(before.view(torch.uint8), after.view(torch.uint8)))

    def test_local_measurement_does_not_resuspend_previous_failure(self):
        for runner in (PreparedRunner, BatchRunner):
            r = make(runner(), mode='daily', exchange=lambda x: self.fail('idle exchange'))
            r.failure = 'prior failure'
            r.measurement = True
            self.invoke(r)
            self.assertFalse(r.daily_suspended)
            self.assertEqual(r.failure, 'prior failure')
            self.assertTrue(r.logits['x'][0]['request_row_join'])
            self.assertIsNotNone(r.logits['x'][0]['full'])

    def test_quarantine_still_checks_the_group(self):
        for mode in ('daily', 'acceptance'):
            seen = []
            r = make(mode=mode, exchange=lambda x: seen.append(x) or [x])
            r.quarantined = True
            with self.assertRaisesRegex(RuntimeError, 'WORKER_BLOCKED'):
                self.invoke(r)
            self.assertEqual(len(seen), 1)
            self.assertEqual(r.runner.model_calls, 0)

    def test_suspended_sampler_retains_join_and_never_mutates(self):
        from fault_injection.b3.daily_recovery import defer
        seen = []
        r = make(mode='daily', exchange=lambda x: seen.append(x) or [x])
        r.measurement = True
        baseline = self.invoke(r)
        r.enable('b3.row18.norm_output', 'owner', 1)
        seen.clear()
        self.assertTrue(defer(r, 'first error'))
        r.runner.execute_model(SimpleNamespace(num_scheduled_tokens={'x': 1}))
        out = r.runner.sample_tokens()
        self.assertEqual(len(seen), 7)
        self.assertEqual(r.failure, 'first error')
        self.assertTrue(torch.equal(out, baseline))
        self.assertTrue(r.logits['x'][0]['request_row_join'])
        self.assertEqual(r.counts.sum().item(), 0)
        receipt = r.clean('owner', 1)
        self.assertEqual(receipt['final']['failure'], 'first error')
        self.assertTrue(torch.equal(self.invoke(r), baseline))
        self.assertFalse(r.daily_suspended)
