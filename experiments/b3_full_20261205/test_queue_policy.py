import tempfile
import unittest
from pathlib import Path
from queue_policy import Timing, hang_reason, safe_cleanup, Checkpoints


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.timing = Timing(2, {'inject': .1, 'clean': 1}, 10, {'window': 'measured'})

    def reason(self, **changes):
        values = dict(now=400, waiting=True, last_progress=399, heartbeat=399)
        values.update(changes)
        return hang_reason(self.timing, **values)

    def test_independent_hang_triggers_and_boundary(self):
        self.assertIsNone(self.reason())
        self.assertIsNone(self.reason(last_progress=100))
        self.assertEqual(self.reason(last_progress=99), 'REQUEST_PROGRESS_STOPPED')
        self.assertEqual(self.reason(heartbeat=389), 'HEARTBEAT_STOPPED')
        self.assertEqual(self.reason(capacity_wait=True, kv_usage=0), 'CAPACITY_WITHOUT_WORK')
        self.assertEqual(self.reason(capacity_wait=True, npu_idle=True), 'CAPACITY_WITHOUT_WORK')
        self.assertIsNone(self.reason(waiting=False, capacity_wait=True, kv_usage=0))
        self.assertEqual(self.reason(control='inject', control_started=398), 'CONTROL_TIMEOUT')

    def test_diagnose_then_standard_clean_then_stop_only_if_unproven(self):
        events = []
        def collect(): events.append('diagnostics'); return {}
        def clean(): events.append('clean'); return {'exit_code': 0, 'all_ranks_restored': True}
        def stop(): events.append('stop'); return {'stopped': True}
        def write(result): events.append('pause')
        result = safe_cleanup(active=True, collect=collect, clean=clean, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'clean', 'pause'])
        self.assertEqual(result['recovery'], 'PROVEN')
        events.clear()
        result = safe_cleanup(active=True, collect=collect, clean=lambda: {}, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'stop', 'pause'])
        self.assertEqual(result['recovery'], 'UNPROVEN')
        events.clear()
        result = safe_cleanup(active=None, collect=collect, clean=lambda: {}, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'stop', 'pause'])
        self.assertEqual(result['recovery'], 'UNPROVEN')

    def test_checkpoint_identity_sha_and_two_repairs(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = Checkpoints(root, 'a' * 64, [2, 5])
            file = Path(root) / 'evidence.json';file.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'AUDIT_INCOMPLETE'):
                ledger.complete('one', [file], [{'rank': 2, 'clean': True, 'recovery_required': False}])
            ledger.complete('one', [file], [{'rank': r, 'clean': True, 'recovery_required': False} for r in [2,5]])
            ledger.verify_completed()
            file.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'EVIDENCE_CHANGED'):
                ledger.verify_completed()
            with self.assertRaisesRegex(ValueError, 'IDENTITY_CHANGED'):
                Checkpoints(root, 'b' * 64, [2,5])
            ledger.record_failure('two', 'timeout')
            for i in range(2):
                self.assertTrue(ledger.reviewed_repair('two', category='tool', scope='item', reason=str(i), patch_sha256='c'*64))
            self.assertFalse(ledger.reviewed_repair('two', category='tool', scope='shared', reason='still failed', patch_sha256='d'*64))
            self.assertEqual(ledger.state['phase'], 'BLOCKED_SHARED')


if __name__ == '__main__':
    unittest.main()
