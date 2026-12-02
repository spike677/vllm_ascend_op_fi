import unittest
from types import SimpleNamespace
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.census import tensor_format

class CensusFormatTests(unittest.TestCase):
    def test_cpu_auxiliary_never_calls_npu_operator(self):
        import torch
        def forbidden(t):raise AssertionError('CPU sent to NPU operator')
        self.assertEqual(tensor_format(torch.ones(2),forbidden),dict(format=None,format_reason='NON_NPU_STORAGE',device='cpu',physical_storage_bytes=8))
    def test_device_query_errors_are_not_hidden_as_nd(self):
        tensor=SimpleNamespace(device=SimpleNamespace(type='npu'))
        self.assertEqual(tensor_format(tensor,lambda t:29)['format'],29)
        tensor.element_size=lambda:1
        self.assertEqual(tensor_format(tensor,lambda t:29,lambda t:4096)['physical_storage_bytes'],4096)
        def failed(t):raise RuntimeError('device failure')
        with self.assertRaisesRegex(RuntimeError,'device failure'):tensor_format(tensor,failed)
