import enum
import types
import unittest
from fault_injection.b3.kv_route_sources import collect

FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE=512
class Mode(enum.Enum):NONE=0
def using_paged_attention(*args):raise AssertionError('Never execute route during survey')
def forward_impl(*args):return using_paged_attention(*args)

class KVRouteSourcesTests(unittest.TestCase):
    def test_actual_config_and_source_are_facts_not_permission(self):
        impl=types.SimpleNamespace(head_size=256,sliding_window=None,vllm_config=types.SimpleNamespace(
            speculative_config=None,model_config=types.SimpleNamespace(enforce_eager=True),
            compilation_config=types.SimpleNamespace(cudagraph_mode=Mode.NONE)))
        facts,refs,sources=collect(impl,forward_impl)
        self.assertTrue(facts['complete']);self.assertFalse(facts['binding_granted'])
        self.assertEqual((facts['graph_mode_name'],facts['large_head_fallback']),('NONE',512))
        self.assertEqual(len(sources),2)
        impl.vllm_config.compilation_config.cudagraph_mode=None
        self.assertFalse(collect(impl,forward_impl)[0]['complete'])

    def test_missing_selector_does_not_guess_route_from_eager(self):
        self.assertFalse(collect(None,lambda:None)[0]['complete'])
