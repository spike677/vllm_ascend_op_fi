"""CPU reproduction only: opaque op / direct apply / observer re-entry.

This is not an installed backend adapter or evidence of NPU compatibility.
"""
import unittest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Recorder(TorchDispatchMode):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.events.append(func._schema.name)
        return result


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.fail = False

    def apply_quantized(self, x):
        self.calls += 1
        if self.fail:
            raise RuntimeError('CPU_PROBE_FIRST_FAILURE')
        # Several inner operators; none changes the input or global RNG.
        return torch.mm(torch.round(x), torch.eye(x.shape[-1]))

    def forward(self, x):
        return self.apply_quantized(x)


class OpaqueObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = torch.library.Library('dcat_p3_readonly_probe', 'DEF')
        cls.library.define('opaque(Tensor x) -> Tensor')
        cls.projection = Projection()
        cls.library.impl('opaque', lambda x: cls.projection.apply_quantized(x), 'CPU')

    def setUp(self):
        self.projection.calls = 0
        self.projection.fail = False
        self.input = torch.tensor([[1.25, 2.5], [-3.75, 4.0]])

    def test_outer_capture_misses_inner_ops_and_direct_apply_skips_forward_hook(self):
        events, hooks = [], []
        handle = self.projection.register_forward_hook(lambda *args: hooks.append(True))
        try:
            with Recorder(events):
                result = torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        finally:
            handle.remove()
        self.assertEqual(events, ['dcat_p3_readonly_probe::opaque'])
        self.assertEqual(hooks, [])
        self.assertEqual(self.projection.calls, 1)
        self.assertTrue(torch.equal(result, torch.round(self.input)))

    def test_reentry_at_direct_apply_records_inner_ops_once_and_preserves_result_rng(self):
        baseline = torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        original = self.projection.apply_quantized
        events, inner = [], []
        before = torch.get_rng_state().clone()
        calls = self.projection.calls
        def observed(x):
            with Recorder(inner):
                return original(x)
        self.projection.apply_quantized = observed
        try:
            with Recorder(events):
                result = torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        finally:
            del self.projection.apply_quantized
        self.assertEqual(events, ['dcat_p3_readonly_probe::opaque'])
        self.assertEqual(inner.count('aten::round'), 1)
        self.assertEqual(inner.count('aten::mm'), 1)
        self.assertEqual(self.projection.calls - calls, 1)
        self.assertTrue(torch.equal(result, baseline))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertNotIn('apply_quantized', vars(self.projection))

    def test_failure_unwinds_inner_mode_and_does_not_replay_operator(self):
        original = self.projection.apply_quantized
        inner = []
        def observed(x):
            with Recorder(inner):
                return original(x)
        self.projection.apply_quantized = observed
        self.projection.fail = True
        try:
            with self.assertRaisesRegex(RuntimeError, 'CPU_PROBE_FIRST_FAILURE'):
                torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        finally:
            del self.projection.apply_quantized
            self.projection.fail = False
        self.assertEqual(self.projection.calls, 1)
        torch.add(self.input, 1)
        self.assertEqual(inner, [])
        self.assertTrue(torch.equal(torch.ops.dcat_p3_readonly_probe.opaque(self.input), torch.round(self.input)))

    def test_python_api_wrapper_sees_inner_call_while_dispatch_only_sees_outer(self):
        from unittest.mock import patch
        events, api_events, hooks = [], [], []
        original_round = torch.round
        original_mm = torch.mm
        baseline = torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        before = torch.get_rng_state().clone()
        calls = self.projection.calls
        def wrapped_round(*args, **kwargs):
            api_events.append(dict(channel='python_api_wrapper', name='torch.round'))
            return original_round(*args, **kwargs)
        def wrapped_mm(*args, **kwargs):
            api_events.append(dict(channel='python_api_wrapper', name='torch.mm'))
            return original_mm(*args, **kwargs)
        handle = self.projection.register_forward_hook(lambda *args: hooks.append(True))
        try:
            with patch.object(torch, 'round', wrapped_round), patch.object(torch, 'mm', wrapped_mm):
                with Recorder(events):
                    result = torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        finally:
            handle.remove()
        self.assertEqual(events, ['dcat_p3_readonly_probe::opaque'])
        self.assertEqual([e['name'] for e in api_events], ['torch.round', 'torch.mm'])
        self.assertEqual(hooks, [])
        self.assertEqual(self.projection.calls - calls, 1)
        self.assertIs(torch.round, original_round)
        self.assertIs(torch.mm, original_mm)
        self.assertTrue(torch.equal(result, baseline))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_cached_python_reference_bypasses_later_api_wrapper(self):
        from unittest.mock import patch
        cached_round = torch.round
        calls = []
        def wrapped(*args, **kwargs):
            calls.append(True)
            return cached_round(*args, **kwargs)
        with patch.object(torch, 'round', wrapped):
            cached_result = cached_round(self.input)
            self.assertEqual(calls, [])
            dynamic_result = torch.round(self.input)
        self.assertEqual(calls, [True])
        self.assertTrue(torch.equal(cached_result, dynamic_result))
        self.assertIs(torch.round, cached_round)

    def test_python_api_failure_restores_binding_and_preserves_first_exception(self):
        from unittest.mock import patch
        original_mm = torch.mm
        first = RuntimeError('CPU_API_FIRST_FAILURE')
        calls = []
        def failed(*args, **kwargs):
            calls.append(True)
            raise first
        with patch.object(torch, 'mm', failed):
            with self.assertRaises(RuntimeError) as caught:
                torch.ops.dcat_p3_readonly_probe.opaque(self.input)
        self.assertIs(caught.exception, first)
        self.assertEqual(calls, [True])
        self.assertEqual(self.projection.calls, 1)
        self.assertIs(torch.mm, original_mm)
        self.assertTrue(torch.equal(torch.ops.dcat_p3_readonly_probe.opaque(self.input), torch.round(self.input)))


if __name__ == '__main__':
    unittest.main()
