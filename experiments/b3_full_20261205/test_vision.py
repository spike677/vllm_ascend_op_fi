import types
import unittest
import itertools
import torch
from fault_injection.b3.vision import VisionMode,validate,quant2
from fault_injection.b3.primitives import mantissa
from fault_injection.b3.runtime import Runtime,Consumption
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class VisionTests(unittest.TestCase):
    def test_all_operand_modes_real_conv_geometry_and_unchanged_parameters(self):
        module=torch.nn.Conv3d(2,3,(2,16,16),stride=(2,16,16),dtype=torch.bfloat16).eval()
        module.requires_grad_(False);x=torch.linspace(-2,2,2048).reshape(2,2,2,16,16).to(torch.bfloat16)
        weight,bias=module.weight.clone(),module.bias.clone();validate(module)
        for handler,mode in itertools.product(('compute_precision','operand_cast','operand_quant','input_quant','padding'),('daily','acceptance')):
            r=types.SimpleNamespace(recipe={'handler':handler},indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),
                                    pending={},failure=None,weight_pointers={},kv_pointers={})
            if mode=='acceptance':
                r.acceptance_trace=AcceptanceTrace(mode=mode,rank=0,owner='o',generation=1,recipe_sha256='a'*64)
                r.sequence=1;r.request_ids=['a','b'];r.trace_pending={};r.targets=['s']
                r._trace_consumed=types.MethodType(Runtime._trace_consumed,r)
            with Consumption(r),VisionMode(r,'s',module):
                actual=module(x);actual.add(1)
            a,b,c=x,weight,bias;padding=0
            if handler=='padding':
                # Independent placement oracle: original bytes begin at y=x=15.
                padded=torch.zeros((2,2,2,31,31),dtype=x.dtype)
                padded[:,:,:,15:,15:]=x;a=padded
            elif handler in ('compute_precision','operand_cast'):
                a,b,c=(mantissa(t.half(),0) for t in (a,b,c))
            elif handler=='operand_quant':a,b=quant2(a),quant2(b)
            else:a=quant2(a)
            expected=torch.nn.functional.conv3d(a,b,c,stride=(2,16,16),padding=padding).to(x.dtype)
            self.assertTrue(torch.equal(actual,expected),handler)
            self.assertEqual(tuple(actual.shape),(2,3,1,1,1))
            self.assertTrue(torch.equal(module.weight,weight));self.assertTrue(torch.equal(module.bias,bias))
            self.assertEqual(r.counts.tolist(),[[1,1,0]])
            if mode=='acceptance':
                self.assertTrue(r.acceptance_trace.summary()['complete'])
                self.assertTrue(all('convolution' in e['readers'][0] for e in r.acceptance_trace.events))

    def test_asymmetric_padding_preserves_grid_and_only_top_left_pixel_is_consumed(self):
        module=torch.nn.Conv3d(1,1,(2,16,16),stride=(2,16,16)).eval()
        x=torch.ones(1,1,2,16,16)
        real=torch.nn.functional.conv3d(x,module.weight,module.bias,stride=(2,16,16),padding=(0,15,15))
        self.assertEqual(tuple(real.shape),(1,1,1,2,2))
        validate(module,'padding');module.requires_grad_(False)
        with torch.no_grad():module.weight.fill_(1);module.bias.zero_()
        before={key:value.clone() for key,value in module.state_dict().items()}
        r=types.SimpleNamespace(recipe={'handler':'padding'},indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),
                                pending={},failure=None,weight_pointers={},kv_pointers={})
        with Consumption(r),VisionMode(r,'s',module):
            result=module(x);result.add(1)
        self.assertEqual(tuple(result.shape),(1,1,1,1,1))
        self.assertEqual(result.item(),2.)  # One pixel from each of two temporal planes.
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertTrue(torch.equal(x,torch.ones_like(x)))
        for key,value in module.state_dict().items():self.assertTrue(torch.equal(value,before[key]))
        self.assertEqual(module.padding,(0,0,0));self.assertEqual(module.stride,(2,16,16))

    def test_mismatched_real_forward_and_geometry_refuse(self):
        module=torch.nn.Conv3d(2,3,(2,16,16)).eval()
        module._forward_method=lambda x:x;module.forward_oot=lambda x:x
        with self.assertRaisesRegex(ValueError,'FORWARD_OOT'):validate(module)
        del module._forward_method
        r=types.SimpleNamespace(recipe={'handler':'padding'},indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),failure=None)
        x=torch.ones(1,2,2,16,16)
        with VisionMode(r,'s',module):result=module(x)
        self.assertEqual(r.failure,'B3_VISUAL_ACTUAL_CONV_GEOMETRY_CHANGED')
        self.assertEqual(r.counts.tolist(),[[0,0,1]])
