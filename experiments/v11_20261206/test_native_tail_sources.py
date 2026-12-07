import copy
import unittest
from unittest.mock import patch
from fault_injection.b3.native_tail_join import backend_review
from fault_injection.b3.kv_backend_binding import BACKEND_SHA,TABLE_SHA

class NativeTailSourceTests(unittest.TestCase):
    def test_additional_native_source_does_not_hide_required_backend_identity(self):
        report=dict(phase='baseline',rank=0,members=[0,1],roles={'attention.full_attention_backend':['layer']},
            head_sources={'layer':{}},route_sources={'layer':{}},
            sources={'layer':[dict(name=n,source_path='/actual/backend.py',source_sha256=BACKEND_SHA)
                for n in ('reshape_and_cache','forward_impl')]+[dict(source_path='/original/native.py',source_sha256='a'*64)]},
            block_table_sources=[dict(functions=[dict(source_sha256=TABLE_SHA)])])
        io=dict(calls=[dict(site='layer',mapping={'cache_shape':[8,128,1,256]})])
        with patch('fault_injection.b3.native_tail_join.review_io',return_value=io),patch('fault_injection.b3.native_tail_join.local_heads'),patch('fault_injection.b3.native_tail_join.reader_routes'):
            self.assertIn('layer',backend_review(report,{})['heads'])
            bad=copy.deepcopy(report);bad['sources']['layer'][0]['source_sha256']='b'*64
            with self.assertRaisesRegex(ValueError,'SOURCE_UNREVIEWED'):backend_review(bad,{})
            bad=copy.deepcopy(report);bad['sources']['layer']=bad['sources']['layer'][1:]
            with self.assertRaisesRegex(ValueError,'SOURCE_UNREVIEWED'):backend_review(bad,{})
