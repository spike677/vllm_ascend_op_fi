import copy
import unittest
from test_quant_contract_join import sample
from fault_injection.b3.native_input_join import review_native_pairs
from fault_injection.b3.quant_contract_join import review_float_pages
from fault_injection.b3.environment import fingerprint

def pages(events):
    value=dict(capture_id='cpu-native20',rank=0,cursor=0,next_cursor=len(events),total_events=len(events),
        events=events,truncated=False,errors=[],active_frames=0,complete=True)
    value['sha256']=fingerprint(value);return [value]

def fixture():
    b,e,ops=sample()
    return [dict(kind='frame_begin',frame=1,sequence=0,scheduler_notices=[{'p':3}]),b,*ops,e,
        dict(kind='module_output',frame=1,sequence=5,site=b['site'],apply_call_id=b['apply_call_id'],outputs=e['outputs']),
        dict(kind='frame_end',frame=1,sequence=6)]

class NativePairScopeTests(unittest.TestCase):
    def test_native_input_proves_qmm_without_granting_output_consumption(self):
        events=fixture();p=review_native_pairs(pages(events),{'layer.proj'},handler='input_buffer_swap')
        self.assertFalse(p['C02_granted']);self.assertFalse(p['C03_granted'])
        with self.assertRaisesRegex(ValueError,'OUTPUT_NUMERIC_READ_UNPROVEN'):
            review_float_pages(pages(events),{'layer.proj'},handler='input_buffer_swap')
    def test_wrong_scale_missing_layer_and_foreign_handler_reject(self):
        events=fixture();events[3]['inputs']['pertoken_scale'][0]['storage_id']='foreign'
        # fixture scale object is shared with DQ; break only QMM's binding.
        events=fixture();events[3]['inputs']['pertoken_scale']=copy.deepcopy(events[3]['inputs']['pertoken_scale'])
        events[3]['inputs']['pertoken_scale'][0]['storage_id']='foreign'
        with self.assertRaisesRegex(ValueError,'SCALE_JOIN'):review_native_pairs(pages(events),{'layer.proj'},handler='input_buffer_swap')
        with self.assertRaises(ValueError):review_native_pairs(pages(fixture()),{'layer.proj','missing'},handler=None)
        with self.assertRaisesRegex(ValueError,'HANDLER_SCOPE'):review_native_pairs(pages(fixture()),{'layer.proj'},handler='requant_output')
