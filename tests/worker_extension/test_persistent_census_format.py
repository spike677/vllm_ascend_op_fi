import unittest
from types import SimpleNamespace
from external_persistent_census import tensor_format

class CensusFormatTests(unittest.TestCase):
    def test_cpu_auxiliary_never_calls_npu_operator(self):
        import torch
        def forbidden(t):raise AssertionError('CPU sent to NPU operator')
        self.assertEqual(tensor_format(torch.ones(2),forbidden),dict(format=None,format_reason='NON_NPU_STORAGE',device='cpu'))
    def test_device_query_errors_are_not_hidden_as_nd(self):
        tensor=SimpleNamespace(device=SimpleNamespace(type='npu'))
        self.assertEqual(tensor_format(tensor,lambda t:29)['format'],29)
        def failed(t):raise RuntimeError('device failure')
        with self.assertRaisesRegex(RuntimeError,'device failure'):tensor_format(tensor,failed)
