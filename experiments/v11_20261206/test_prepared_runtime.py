import dataclasses,types,unittest
from unittest.mock import patch
import torch
from fault_injection.b3 import quant
from fault_injection.b3.prepared_runtime import end_frame,clear_after_recovery,pending
from fault_injection.b3.primitives import activation_quant
from fault_injection.b3.runtime import Consumption,Runtime

@dataclasses.dataclass(frozen=True)
class PreparedLinearInput:
    quantized:torch.Tensor
    scale:torch.Tensor
    output_dtype:torch.dtype

@torch.library.custom_op('m4_linear::npu_dynamic_quant',mutates_args=())
def dynamic(x:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    scale=x.float().abs().amax(-1)/127
    return (x.float()/scale.unsqueeze(-1)).round().clamp(-128,127).to(torch.int8),scale

@torch.library.custom_op('m4_linear::npu_quant_matmul',mutates_args=())
def matmul(x1:torch.Tensor,x2:torch.Tensor,scale:torch.Tensor,pertoken_scale:torch.Tensor,bias:torch.Tensor|None=None,output_dtype:torch.dtype=torch.bfloat16)->torch.Tensor:
    value=(x1.float()@x2.float())*scale.reshape(1,-1)*pertoken_scale.reshape(-1,1)
    if bias is not None:value=value+bias
    return value.to(output_dtype)

class AscendW8A8DynamicLinearMethod:
    def prepare_input_for_overlap(self,layer,x):
        if x.dim()!=2:return None
        q,s=dynamic(x);return PreparedLinearInput(q,s,x.dtype)
    def apply(self,layer,x,bias=None,tp_rank=0):
        if isinstance(x,PreparedLinearInput):q,s,d=x.quantized,x.scale,x.output_dtype
        else:q,s=dynamic(x);d=x.dtype
        return matmul(q,layer.weight,layer.weight_scale,s,bias,d)

def setup(handler,scheme=None):
    scheme=scheme or AscendW8A8DynamicLinearMethod()
    layer=types.SimpleNamespace(weight=torch.tensor([[1,2],[3,4],[-1,2],[3,-2]],dtype=torch.int8),weight_scale=torch.tensor([.2,.4]),quant_method=types.SimpleNamespace(quant_method=scheme))
    r=types.SimpleNamespace(rank=0,owner='owner',generation=1,sequence=1,request_ids=['a','b'],in_step=True,
        recipe={'kind':'quant','handler':handler},indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),
        pending={},failure=None,acceptance_trace=None,permanent_bindings=[],model_device=torch.device('cpu'),
        weight_pointers={},kv_pointers={},measurement=False,kv_ledger=None)
    r._pin=lambda *a,**kw:Runtime._pin(r,*a,**kw)
    with patch.object(quant,'validated_sites',return_value={'site':layer}):quant.install(r)
    return r,layer,scheme

class PreparedRuntimeTests(unittest.TestCase):
    def setUp(self):self.x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)

    def test_seven_handlers_reach_one_qmm_and_preserve_producer_bytes(self):
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output'):
            with self.subTest(handler=handler):
                r,layer,s=setup(handler);value=s.prepare_input_for_overlap(layer,self.x)
                original=(self.x.clone(),value.quantized.clone(),value.scale.clone());q,scale=value.quantized,value.scale
                if handler in ('saturation','requant','floor','batch'):q,scale=activation_quant(self.x,scale,handler)
                if handler=='scale_over':scale=scale*64
                if handler=='scale_transfer':scale=scale/256
                expected=matmul(q,layer.weight,layer.weight_scale,scale)
                if handler=='requant_output':
                    scale=value.scale.reshape(-1,1)/256
                    expected=(torch.round(expected.float()/scale).clamp(-128,127)*scale).to(expected.dtype)
                with Consumption(r):actual=s.apply(layer,value)+0
                end_frame(r)
                self.assertTrue(torch.equal(actual,expected));self.assertIsNone(r.failure)
                self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(pending(r),0)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(original,(self.x,value.quantized,value.scale))))

    def test_disabled_adapter_does_not_keep_records_or_change_output(self):
        r,layer,s=setup('saturation');r.owner=None
        value=s.prepare_input_for_overlap(layer,self.x);actual=s.apply(layer,value)
        self.assertTrue(torch.equal(actual,matmul(value.quantized,layer.weight,layer.weight_scale,value.scale)))
        self.assertEqual(pending(r),0);self.assertEqual(r.counts.tolist(),[[0,0,0]])

    def test_acceptance_proves_actual_private_operands_and_output_reader(self):
        from fault_injection.b3.acceptance_trace import AcceptanceTrace
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output'):
            with self.subTest(handler=handler):
                r,layer,s=setup(handler)
                r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner=r.owner,generation=r.generation,recipe_sha256='c'*64)
                r.trace_pending={};r.targets=['site'];r.weight_trace_readers={}
                r._trace_replacement=types.MethodType(Runtime._trace_replacement,r)
                r._trace_consumed=types.MethodType(Runtime._trace_consumed,r)
                value=s.prepare_input_for_overlap(layer,self.x)
                saved=(value.quantized.clone(),value.scale.clone(),self.x.clone())
                with Consumption(r):
                    result=s.apply(layer,value)
                    if handler=='requant_output':self.assertFalse(r.acceptance_trace.summary()['complete'])
                    result+0
                self.assertIsNone(r.failure);self.assertEqual(r.counts.tolist(),[[1,1,0]])
                self.assertTrue(r.acceptance_trace.summary()['complete'])
                reader='aten::add' if handler=='requant_output' else 'm4_linear::npu_quant_matmul'
                self.assertTrue(all(e['readers']==[reader] for e in r.acceptance_trace.events))
                self.assertEqual(len(r.acceptance_trace.events),2 if handler in ('saturation','requant','floor','batch') else 1)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(saved,(value.quantized,value.scale,self.x))))

    def test_acceptance_reference_refusal_keeps_original_pair_and_one_qmm(self):
        from fault_injection.b3 import quant_trace
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer'):
            with self.subTest(handler=handler):
                r,layer,s=setup(handler);r.acceptance_trace=object()
                value=s.prepare_input_for_overlap(layer,self.x)
                expected=matmul(value.quantized,layer.weight,layer.weight_scale,value.scale)
                with patch.object(quant_trace,'prepare',side_effect=ValueError('TEST_BAD_REFERENCE')):
                    actual=s.apply(layer,value)
                self.assertTrue(torch.equal(actual,expected));self.assertEqual(r.failure,'TEST_BAD_REFERENCE')
                self.assertEqual(r.counts.tolist(),[[0,0,1]]);self.assertEqual(pending(r),0)

    def test_unobserved_modified_and_stale_are_refused_without_injection(self):
        for failure in ('unobserved','modified','owner','generation','frame','request'):
            with self.subTest(failure=failure):
                r,layer,s=setup('scale_over')
                if failure=='unobserved':q,scale=dynamic(self.x);value=PreparedLinearInput(q,scale,self.x.dtype)
                else:value=s.prepare_input_for_overlap(layer,self.x)
                if failure=='modified':value.quantized.add_(1)
                if failure=='owner':r.owner='different'
                if failure=='generation':r.generation+=1
                if failure=='frame':r.sequence+=1
                if failure=='request':r.request_ids=['foreign']
                actual=s.apply(layer,value)
                self.assertTrue(torch.equal(actual,matmul(value.quantized,layer.weight,layer.weight_scale,value.scale)))
                self.assertIn('M4_PREPARED_',r.failure);self.assertEqual(r.counts.tolist(),[[0,0,1]])
                clear_after_recovery(r);self.assertEqual(pending(r),0)

    def test_unconsumed_and_budget_are_reported_until_clean(self):
        r,layer,s=setup('saturation');s.prepare_input_for_overlap(layer,self.x)
        end_frame(r);self.assertEqual(r.failure,'M4_PREPARED_UNCONSUMED_INPUT');self.assertEqual(pending(r),1)
        clear_after_recovery(r);self.assertEqual(pending(r),0)
        r.failure=None;r.prepared_input_ledger.byte_limit=1
        value=s.prepare_input_for_overlap(layer,self.x);actual=s.apply(layer,value)
        self.assertEqual(r.failure,'M4_PREPARED_BYTE_BUDGET');self.assertEqual(pending(r),0)
        self.assertTrue(torch.equal(actual,matmul(value.quantized,layer.weight,layer.weight_scale,value.scale)))

    def test_unadapted_handler_including_row39_never_claims_hit(self):
        for handler,kind in [('accumulation_range','quant'),('input_gain','input'),('input_buffer_swap','native_input')]:
            r,layer,s=setup(handler);r.recipe['kind']=kind
            value=s.prepare_input_for_overlap(layer,self.x);actual=s.apply(layer,value)
            self.assertEqual(r.failure,'M4_PREPARED_HANDLER_NOT_ADAPTED');self.assertEqual(r.counts.tolist(),[[0,0,1]])
            self.assertTrue(torch.equal(actual,matmul(value.quantized,layer.weight,layer.weight_scale,value.scale)))

    def test_single_request_batch_stays_zero_and_tensor_path_keeps_working(self):
        r,layer,s=setup('batch');r.request_ids=['a'];value=s.prepare_input_for_overlap(layer,self.x)
        s.apply(layer,value);self.assertEqual(r.counts.tolist(),[[0,0,0]]);self.assertEqual(r.skipped_batch_frames,1)
        r,layer,s=setup('scale_transfer');actual=s.apply(layer,self.x)
        q,scale=dynamic(self.x);self.assertTrue(torch.equal(actual,matmul(q,layer.weight,layer.weight_scale,scale/256)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]])

    def test_foreign_producer_binding_rejected_before_install(self):
        scheme=AscendW8A8DynamicLinearMethod();scheme.prepare_input_for_overlap=lambda *a:None
        with self.assertRaisesRegex(ValueError,'FOREIGN_BINDING'):setup('saturation',scheme)

if __name__=='__main__':unittest.main()
