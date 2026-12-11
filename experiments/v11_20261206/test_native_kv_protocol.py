import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3.native_kv_protocol import check
from fault_injection.b3.unreviewed_path import UnreviewedPath


def fixture():
    cfg=NS(compilation_config=NS(cudagraph_mode=NS(name='NONE')))
    impl=NS(head_size=128,vllm_config=cfg)
    return NS(layers=[NS(self_attn=NS(attn=NS(impl=impl)))]),impl


class Tests(unittest.TestCase):
    def test_fia_geometry_and_trusted_library_required(self):
        decoder,impl=fixture()
        with patch('fault_injection.b3.native_kv_protocol.check_paged') as paged,patch('fault_injection.b3.native.configuration',return_value={}) as config:
            check(object(),decoder);paged.assert_called_once();config.assert_called_once()
    def test_pa_fallback_and_graph_rejected_before_library(self):
        for head,mode in ((16,'NONE'),(512,'NONE'),(128,'FULL_DECODE_ONLY'),(128,None)):
            decoder,impl=fixture();impl.head_size=head;impl.vllm_config.compilation_config.cudagraph_mode=NS(name=mode)
            with patch('fault_injection.b3.native_kv_protocol.check_paged'),patch('fault_injection.b3.native.configuration') as config:
                with self.assertRaises(UnreviewedPath):check(object(),decoder)
                config.assert_not_called()
    def test_missing_or_wrong_library_not_bypassed(self):
        decoder,_=fixture()
        with patch('fault_injection.b3.native_kv_protocol.check_paged'),patch('fault_injection.b3.native.configuration',side_effect=ValueError('SHA_MISMATCH')):
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):check(object(),decoder)
