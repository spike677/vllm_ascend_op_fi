import inspect
import types
import unittest

import torch
from fault_injection.b3.quant_contract_observer import QuantObserver
from fault_injection.b3.quant_contracts import QuantContracts


class Scheme:
    def __init__(self):self.calls=0

    def apply(self,layer,x,bias=None,tp_rank=0):
        self.calls+=1
        result=x@layer.weight
        return result if bias is None else result+bias


def setup():
    layer=types.SimpleNamespace(weight=torch.ones(4,3),weight_scale=torch.ones(3))
    runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['a'],req_id_to_index={'a':0}))
    observer=QuantObserver(torch.nn.Identity(),runner,rank=0)
    scheme=Scheme()
    return layer,scheme,observer


class QuantCaptureTests(unittest.TestCase):
    def test_one_real_apply_returns_original_result_then_restores_method_identity(self):
        layer,scheme,o=setup();old=scheme.apply
        x=torch.arange(8,dtype=torch.float32).reshape(2,4)
        expected=scheme.apply(layer,x);rng=torch.random.get_rng_state().clone()
        QuantContracts._observe_apply(o,'layer.proj',layer,scheme,old,inspect.signature(type(scheme).apply))
        with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'a':2}),),{}):
            result=scheme.apply(layer,x)
        self.assertEqual(scheme.calls,2)
        self.assertTrue(torch.equal(result,expected))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        boundaries=[e for e in o.events if e['kind'].startswith('quant_apply_')]
        self.assertEqual([e['kind'] for e in boundaries],['quant_apply_begin','quant_apply_end'])
        self.assertEqual(boundaries[0]['apply_call_id'],boundaries[1]['apply_call_id'])
        self.assertTrue(boundaries[0]['layer_is_target'])
        self.assertEqual(boundaries[0]['inputs']['x'][0]['shape'],[2,4])
        self.assertEqual(o.errors,[])
        o.remove()
        self.assertIs(scheme.apply.__func__,old.__func__)
        self.assertIs(scheme.apply.__self__,old.__self__)

    def test_capture_metadata_error_does_not_repeat_or_change_original_call(self):
        layer,scheme,o=setup();x=torch.ones(2,4);bias=torch.ones(3)
        def incomplete_signature(self,layer,x):pass
        QuantContracts._observe_apply(o,'layer.proj',layer,scheme,scheme.apply,inspect.signature(incomplete_signature))
        with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'a':2}),),{}):
            result=scheme.apply(layer,x,bias=bias)
        self.assertEqual(scheme.calls,1)
        self.assertTrue(torch.equal(result,torch.full((2,3),5.0)))
        self.assertIn('QUANT_APPLY_INPUT_METADATA:TypeError',o.errors)
        o.remove()
        self.assertFalse(o.page()['complete'])

    def test_foreign_replacement_is_preserved_and_report_is_refused(self):
        layer,scheme,o=setup()
        QuantContracts._observe_apply(o,'layer.proj',layer,scheme,scheme.apply,inspect.signature(type(scheme).apply))
        foreign=lambda *a,**kw:None
        scheme.apply=foreign
        with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):o.remove()
        self.assertIs(scheme.apply,foreign)


if __name__=='__main__':unittest.main()
