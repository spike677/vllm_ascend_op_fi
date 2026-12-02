import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from model_guard_trace import ModelGuardTrace


class GuardTraceTest(unittest.TestCase):
    def fixture(self, root, limit=8):
        p = root / 'fixture.py'
        p.write_text('def model(x):\n if x < 0:\n  raise ValueError("negative")\n return x + 1\n', encoding='utf-8')
        ns = {}
        exec(compile(p.read_text(), str(p), 'exec'), ns)
        checks = [dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       scope='model_step', check_line=i) for i in (2, 3)]
        trace = ModelGuardTrace(root, checks, mechanism='fixture', owner='a', rank=1, step=0, limit=limit)
        return trace, ns['model'], checks

    def test_checks_are_executed_not_inferred_and_failure_propagates(self):
        with tempfile.TemporaryDirectory() as d:
            trace, model, _ = self.fixture(Path(d))
            with trace:
                self.assertEqual(model(2), 3)
                self.assertEqual(model(3), 4)
            self.assertEqual([(c['check_line'], c['executions']) for c in trace.result()['checks']], [(2, 2)])
            trace, model, _ = self.fixture(Path(d))
            with self.assertRaisesRegex(ValueError, 'negative'), trace:
                model(-1)
            self.assertIsNone(sys.gettrace())
            self.assertEqual([c['check_line'] for c in trace.result()['checks']], [2, 3])

    def test_source_binding_control_exclusion_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trace, model, checks = self.fixture(root, limit=1)
            with self.assertRaises(ValueError), trace:
                model(-1)
            self.assertTrue(trace.result()['truncated'])
            args = dict(mechanism='fixture', owner='a', rank=0, step=1)
            bad = dict(checks[0], scope='control')
            with self.assertRaisesRegex(ValueError, 'CONTROL_PATH'):
                ModelGuardTrace(root, [bad], **args)
            (root / 'fixture.py').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SOURCE_CHANGED'):
                ModelGuardTrace(root, checks, **args)

    def test_existing_tracer_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            trace, _, _ = self.fixture(Path(d))
            existing = lambda *args: None
            sys.settrace(existing)
            try:
                with self.assertRaisesRegex(ValueError, 'EXISTING_TRACER'):
                    trace.__enter__()
                self.assertIs(sys.gettrace(), existing)
            finally:
                sys.settrace(None)


if __name__ == '__main__':
    unittest.main()
