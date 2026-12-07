import copy
import unittest
from fault_injection.b3.kv_route_contract import SOURCES,reader_routes


def fixture():
    return dict(complete=True,functions=[dict(name=n,module=m,qualname=q,source_sha256=s) for n,(m,q,s) in SOURCES.items()],
        large_head_fallback=512,head_size=256,enforce_eager=True,
        graph_mode_type='vllm.config.compilation.CUDAGraphMode',graph_mode_name='NONE')


class ReaderRouteContractTests(unittest.TestCase):
    def test_reviewed_eager_selector_excludes_pa_for_all_request_shapes(self):
        p=reader_routes(fixture());self.assertEqual(p['routes'],['C18']);self.assertFalse(p['binding_granted'])
        self.assertEqual(p['reason'],'ACTUAL_REVIEWED_SELECTOR_FALSE_FOR_ALL_SHAPES')

    def test_no_absence_or_version_name_shortcuts(self):
        for change in (
            lambda f:f.update(complete=False),lambda f:f.update(head_size=512),
            lambda f:f.update(enforce_eager=False),lambda f:f.update(graph_mode_name='FULL_DECODE_ONLY'),
            lambda f:f.update(large_head_fallback=None),lambda f:f.update(graph_mode_type='plugin.Mode'),
            lambda f:f['functions'][0].update(source_sha256='0'*64),
            lambda f:f['functions'].append(copy.deepcopy(f['functions'][0])),
        ):
            f=fixture();change(f)
            with self.assertRaises(ValueError):reader_routes(f)
