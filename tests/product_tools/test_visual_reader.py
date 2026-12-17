import unittest

import torch
from torch.nn import functional as F

from fault_injection.b3.service_visual_rows import patch_spans
from fault_injection.b3.service_visual_read import PatchCall,PositionRead


class PatchReader(unittest.TestCase):
    def setUp(self):
        self.m = torch.nn.Conv3d(1,4,(2,16,16),stride=(2,16,16))
        self.x = torch.arange(4*512,dtype=torch.float32).reshape(4,1,2,16,16)/31
        self.spans = patch_spans([[1,2,1],[1,1,2]],4)
        self.opts = dict(stride=self.m.stride,padding=self.m.padding,dilation=self.m.dilation,groups=1)

    def op(self,mode='image_previous',strength=1,measure=True):
        return PatchCall(self.m,self.spans,mode,strength,convolution=True,measure=measure)

    def run_conv(self,call,**kw):
        return call.project(F.conv3d,self.x,self.m.weight,self.m.bias,**(self.opts|kw)).view(4,4)

    def test_position_consumes_exact_tensor(self):
        for mode,amount in (('image_previous',1),('patch_truncate_fp16',10),
                            ('patch_input_e4m3fn',3),('patch_asymmetric',15)):
            call = self.op(mode,amount)
            with torch.inference_mode(),PositionRead(call):
                out = self.run_conv(call)
                out.clone() + torch.zeros_like(out)
                with self.assertRaisesRegex(ValueError,'PATCH_READER_MISSING'):
                    call.finish()
                positions = torch.ones_like(out)
                call.metadata(dict(pos_embeds=positions))
                with self.assertRaisesRegex(ValueError,'PATCH_POSITION'):
                    out+positions.clone()
                result = out + positions
            self.assertTrue(torch.equal(result,out+1))
            proof = call.finish()
            self.assertEqual(proof['reader'],'aten.add.Tensor')
            self.assertGreater(proof['changed'],0)
            self.assertEqual(proof['swaps'],[[0,1],[2,3]] if mode=='image_previous' else [])
            self.assertIsNone(call.output)
            self.assertIsNone(call.bits)

    def test_mutation_or_repeat_is_not_a_hit(self):
        call = self.op(measure=False)
        with torch.inference_mode(),PositionRead(call):
            out = self.run_conv(call)
            positions = torch.zeros_like(out)
            call.metadata(dict(pos_embeds=positions))
            out[0,0].add_(1)
            with self.assertRaisesRegex(ValueError,'PATCH_READER_SOURCE'):
                out+positions
            with self.assertRaisesRegex(ValueError,'PATCH_PROJECTION_OWNER'):
                self.run_conv(call)
        with self.assertRaisesRegex(ValueError,'PATCH_READER_MISSING'):
            call.finish()

    def test_invalid_conv_and_unrelated_reader(self):
        with self.assertRaisesRegex(ValueError,'PATCH_CONV_CONTRACT'):
            self.run_conv(self.op(),groups=2)
        call = self.op()
        with PositionRead(call):
            out = self.run_conv(call)
            torch.ones_like(out) + out
            with self.assertRaisesRegex(ValueError,'PATCH_POSITION'):
                out+out
        with self.assertRaisesRegex(ValueError,'PATCH_READER_MISSING'):
            call.finish()

    def test_linear_patch_has_a_different_reader(self):
        t = torch.nn.Linear(512,4)
        x = self.x.flatten(1)
        call = PatchCall(t,self.spans,'image_previous',1,convolution=False,measure=True)
        y = call.project(F.linear,x,t.weight,t.bias)
        self.assertTrue(torch.equal(y,F.linear(x[[0,0,2,2]],t.weight,t.bias)))
        with self.assertRaisesRegex(ValueError,'PATCH_READER_SOURCE'):
            call.read('blocks.0.norm1',torch.nn.Identity(),y.clone())
        n = torch.nn.RMSNorm(4)
        self.assertTrue(torch.equal(call.read('blocks.0.norm1',n,y),n(y)))
        self.assertEqual(call.finish()['reader'],'blocks.0.norm1')
