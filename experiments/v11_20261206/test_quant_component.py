"""Exercise selector routing, real numeric readers and the clean lifecycle."""
from dataclasses import replace
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3 import quant_component as component
from fault_injection.b3.component_profile import ComponentCandidate
from fault_injection.b3.runtime import Consumption
from test_prepared_runtime import setup, dynamic, matmul


class QuantComponentTests(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)

    def test_actual_tensor_execution_and_reader_use_selected_instance(self):
        r,layer,scheme=setup('scale_transfer')
        selected=r.quant_components['site']
        before=torch.random.get_rng_state().clone()
        actual=scheme.apply(layer,self.x)
        q,s=dynamic(self.x)
        self.assertTrue(torch.equal(actual,matmul(q,layer.weight,layer.weight_scale,s/256)))
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertEqual((selected.calls,selected.reads,selected.inflight),(1,1,0))
        self.assertEqual(selected.last_reader,'m4_linear::npu_quant_matmul')
        self.assertEqual(selected.selected['implementation'],'w8a8_runtime')
        self.assertIn('int8_storage',selected.evidence[0]['matched_facts'])
        component.clean(r);component.clean(r,restored=True)
        self.assertIsNone(selected.epoch)
        self.assertEqual(selected.last_clean['numeric_reads'],1)

    def test_prepared_execution_and_deferred_output_reader_share_binding(self):
        r,layer,scheme=setup('requant_output');c=r.quant_components['site']
        value=scheme.prepare_input_for_overlap(layer,self.x)
        with Consumption(r):
            result=scheme.apply(layer,value)
            self.assertEqual(c.reads,0)
            result+0
        self.assertEqual(c.reads,1)
        self.assertEqual(c.last_reader,'aten::add')
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        component.clean(r);component.clean(r,restored=True)
        self.assertEqual(c.clean_count,1)

    def test_ambiguous_or_missing_facts_refuse_before_any_pin(self):
        good=ComponentCandidate('Quantization','w8a8_runtime','site',0,matched_facts=('fixture',))
        for candidates,reason in [((good,replace(good,confidence=.1)),'AMBIGUOUS'),
                                   ((replace(good,missing_facts=('scale_storage',)),),'FACTS_INCOMPLETE')]:
            with patch.object(component,'candidates',return_value=candidates):
                with self.assertRaisesRegex(ValueError,reason):setup('saturation')

    def test_selector_changes_execution_not_only_metadata(self):
        with patch.object(component,'select_candidate',return_value={'status':'UNKNOWN','reason':'TEST_REFUSAL'}):
            with self.assertRaisesRegex(ValueError,'TEST_REFUSAL'):setup('scale_transfer')

    def test_unsupported_selected_implementation_refuses(self):
        with patch.object(component,'select_candidate',return_value={'status':'CANDIDATE','implementation':'not_implemented'}):
            with self.assertRaisesRegex(ValueError,'NOT_EXECUTABLE'):setup('scale_transfer')

    def test_missing_actual_int8_storage_is_not_fixed_by_name(self):
        r,layer,scheme=setup('saturation')
        layer.weight=layer.weight.float()
        with self.assertRaisesRegex(ValueError,'FACTS_INCOMPLETE'):
            component.select(r,'site',layer,None)

    def test_missing_scale_is_refused(self):
        r,layer,scheme=setup('saturation');del layer.weight_scale
        with self.assertRaisesRegex(ValueError,'FACTS_INCOMPLETE'):
            component.select(r,'site',layer,None)

    def test_other_recipe_on_same_site_does_not_fake_component_read(self):
        r,layer,scheme=setup('saturation');r.recipe={'kind':'transient'}
        component.consumed_index(r,0,'aten::add')
        self.assertEqual(r.quant_components['site'].reads,0)

    def test_failed_framework_call_is_not_replayed_and_clean_checks_owner(self):
        r,layer,scheme=setup('saturation');c=r.quant_components['site'];calls=[]
        def fail():calls.append(1);raise RuntimeError('first')
        with self.assertRaisesRegex(RuntimeError,'first'):c.bind(fail)()
        self.assertEqual(len(calls),1);self.assertEqual(c.inflight,0)
        c.inflight=1
        with self.assertRaisesRegex(ValueError,'NOT_DRAINED'):component.clean(r)
        c.inflight=0;r.owner='other'
        with self.assertRaisesRegex(ValueError,'OWNER_CHANGED'):component.clean(r)

    def test_runtime_clean_calls_selected_component_before_and_after_recovery(self):
        import ast,inspect
        from fault_injection.b3.runtime import Runtime
        # Use the real clean method with deterministic CPU-owned resources.
        r,layer,scheme=setup('scale_transfer');scheme.apply(layer,self.x);r.in_step=False
        r.fence=lambda:None;r.kv_ledger=None;r.native=None;r.hccl_native=None
        r.method_pins=[];r.snapshots=[];r.hooks=[];r.trace_pending={};r.pending_origins={}
        for name in ('weight_trace_regions','weight_trace_readers','weight_pointers','kv_pointers','parents',
                     'native_residuals','native_fia_sources','native_kv_writes'):setattr(r,name,{})
        r.status=lambda:dict(components=component.describe(r));r.audit=lambda:dict(owner=r.owner,pending=len(r.pending))
        result=Runtime.clean(r,'owner',1)
        self.assertTrue(result['restored']);self.assertIsNone(r.owner)
        self.assertEqual(r.quant_components['site'].clean_count,1)
        self.assertIsNone(r.quant_components['site'].epoch)


if __name__=='__main__':unittest.main()
