import types,unittest
from unittest import mock
import torch
from test_quant import dynamic_quant,qmm
from fault_injection.b3.quant import QuantMode,install
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3 import quant_trace
from fault_injection.b3.runtime import Runtime,Consumption


class QuantTraceTests(unittest.TestCase):
    def runtime(self,handler):
        return types.SimpleNamespace(recipe=dict(handler=handler),indices={'site':0},
            counts=torch.zeros((1,3),dtype=torch.int64),pending={},request_ids=['a','b'],sequence=3,failure=None,
            acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='c'*64))

    def test_actual_qmm_required_for_each_private_operand(self):
        x=torch.tensor([[1.,4.,2.,3.],[9.,-4.,3.,1.]],dtype=torch.bfloat16)
        weight=torch.ones((4,2),dtype=torch.int8);scale=torch.ones(2)
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer'):
            with self.subTest(handler=handler):
                r=self.runtime(handler);before=(x.clone(),weight.clone(),scale.clone())
                with QuantMode(r,'site',x):
                    q,s=dynamic_quant(x)
                    self.assertFalse(r.acceptance_trace.summary()['complete'])
                    result=qmm(q,weight,scale,s)
                self.assertTrue(torch.isfinite(result).all())
                self.assertTrue(r.acceptance_trace.summary()['complete'])
                self.assertTrue(all(e['readers']==['b3_quanttest::npu_quant_matmul'] for e in r.acceptance_trace.events))
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,(x,weight,scale))))

    def test_reference_refusal_returns_original_qmm_once_and_no_write_count(self):
        x=torch.tensor([[1.,4.,2.,3.],[9.,-4.,3.,1.]],dtype=torch.bfloat16)
        weight=torch.ones((4,2),dtype=torch.int8);scale=torch.ones(2)
        q,s=dynamic_quant(x);baseline=qmm(q,weight,scale,s)
        r=self.runtime('saturation');mode=QuantMode(r,'site',x)
        with mock.patch.object(quant_trace,'prepare',side_effect=ValueError('TEST_BAD_REFERENCE')):
            with mode:q,s=dynamic_quant(x);result=qmm(q,weight,scale,s)
        self.assertTrue(torch.equal(baseline,result));self.assertEqual(mode.calls,1)
        self.assertEqual(int(r.counts[0,0]),0);self.assertEqual(int(r.counts[0,1]),0)
        self.assertEqual(r.failure,'TEST_BAD_REFERENCE')

    def test_output_requant_waits_for_next_real_reader(self):
        x=torch.tensor([[1.,4.,2.,3.],[9.,-4.,3.,1.]],dtype=torch.bfloat16)
        weight=torch.ones((4,2),dtype=torch.int8);scale=torch.ones(2)
        r=self.runtime('requant_output')
        r.trace_pending={};r.targets=['site'];r.weight_pointers={};r.weight_trace_readers={};r.kv_pointers={};r.kv_ledger=None
        r._trace_replacement=types.MethodType(Runtime._trace_replacement,r)
        r._trace_consumed=types.MethodType(Runtime._trace_consumed,r)
        with Consumption(r):
            with QuantMode(r,'site',x):q,s=dynamic_quant(x);output=qmm(q,weight,scale,s)
            self.assertFalse(r.acceptance_trace.summary()['complete'])
            output*2
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[0]['readers'],['aten::mul'])
        self.assertFalse(r.pending);self.assertFalse(r.trace_pending)

    def test_input_route_proves_real_dynamic_quant_reader_and_private_restore(self):
        class AscendW8A8DynamicLinearMethod:
            def apply(self,layer,x):
                q,s=dynamic_quant(x);return qmm(q,layer.weight,layer.weight_scale,s)
        layer=types.SimpleNamespace(weight=torch.ones((4,2),dtype=torch.int8),weight_scale=torch.ones(2),
            quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()))
        x=torch.tensor([[1.,4.,2.,3.],[9.,-4.,3.,1.]],dtype=torch.bfloat16);before=x.clone()
        r=self.runtime('input_gain');r.recipe['kind']='input';r.owner='o';r.generation=1;r.rank=0
        r.trace_pending={};r.targets=['site'];r.weight_pointers={};r.weight_trace_readers={};r.kv_pointers={};r.kv_ledger=None
        r.model_device=torch.device('cpu');r.target_cache={'input':[('site',layer)]}
        r.catalogue={'input':{'recipe':r.recipe}};r._pin=lambda obj,name,fn,**kw:setattr(obj,name,fn)
        r._trace_replacement=types.MethodType(Runtime._trace_replacement,r)
        r._trace_consumed=types.MethodType(Runtime._trace_consumed,r)
        baseline=layer.quant_method.quant_method.apply(layer,x);install(r)
        with Consumption(r):result=layer.quant_method.quant_method.apply(layer,x)
        self.assertTrue(torch.allclose(result.float(),baseline.float()/256))
        self.assertTrue(torch.equal(before,x));self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[0]['readers'],['b3_quanttest::npu_dynamic_quant'])
