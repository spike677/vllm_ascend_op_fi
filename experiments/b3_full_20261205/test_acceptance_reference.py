import inspect,unittest
import torch
from fault_injection.b3 import acceptance_reference as ref
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class AcceptanceReferenceTests(unittest.TestCase):
    def test_visual_ternary_reference_has_independent_float64_semantics(self):
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            x=torch.tensor([-16.,-.5,0.,.5,16.],dtype=dtype)
            result=ref.visual_ternary_reference(x,evidence=True)
            self.assertEqual(result.value.tolist(),[-1.,-0.,0.,0.,1.])
            self.assertEqual(result.semantics['scope'],'uniform_integer')
            self.assertEqual((result.semantics['lo'],result.semantics['hi']),(-1,1))
            self.assertFalse(result.semantics['byte_gate_satisfied'])
            self.assertEqual(x.tolist(),[-16.,-.5,0.,.5,16.])

    def test_reference_has_no_replacement_input_or_production_math_dependency(self):
        source=inspect.getsource(ref)
        self.assertNotIn('import primitives',source);self.assertNotIn('from .primitives',source)
        self.assertEqual(list(inspect.signature(ref.activation_reference).parameters),['value','scale','mode','evidence'])
        x=torch.tensor([[.25,-.25,10,-10]],dtype=torch.bfloat16);before=x.clone();scale=torch.ones(1)
        q,s=ref.activation_reference(x,scale,'saturation')
        self.assertEqual(q.tolist(),[[64,-64,127,-128]]);self.assertEqual(s.tolist(),[1/256])
        self.assertTrue(torch.equal(x,before));self.assertEqual(scale.item(),1)
        trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        event=trace.begin(site='q',frame=1,request_ids=['r'],eligible=True);bad=q.clone();bad[0,0]+=1
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(event,q,bad,q)
        self.assertEqual(trace.events[event]['counts']['applied'],0)

    def test_pre_scale_and_granularity_do_not_change_the_input(self):
        x=torch.tensor([[[7.,-7.],[1.,-1.]]],dtype=torch.bfloat16)
        self.assertEqual(ref.key_reference(x,granularity='head',format='integer').tolist(),[[[7/16,-7/16],[1/16,-1/16]]])
        self.assertEqual(ref.key_reference(x,granularity='token',format='integer',pre_rope=x*2).tolist(),[[[7/8,-7/8],[7/8,-7/8]]])
        with self.assertRaisesRegex(ValueError,'LAYOUT'):ref.key_reference(x,granularity='token',format='integer',pre_rope=x[:,:,:1])

    def test_output_requant_zero_scale_and_saturation(self):
        x=torch.tensor([[1.,-1.],[9.,-9.]],dtype=torch.bfloat16)
        result=ref.output_requant_reference(x,torch.tensor([1.,0.]))
        self.assertEqual(result.tolist(),[[127/256,-.5],[0.,-0.]])
        with self.assertRaisesRegex(ValueError,'LAYOUT'):ref.output_requant_reference(x,torch.ones(3))

    def test_precision_zero_int8_and_float_inputs_are_independent(self):
        for x in (torch.zeros(3),torch.tensor([-128,-64,0,64,127],dtype=torch.int8),torch.tensor([-7.,1.,7.])):
            before=x.clone();result=ref.precision_reference(x)
            self.assertTrue(torch.equal(x,before));self.assertEqual(result.dtype,x.dtype)
            self.assertNotEqual(result.untyped_storage().data_ptr(),x.untyped_storage().data_ptr())
