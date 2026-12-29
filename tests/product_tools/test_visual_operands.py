import unittest

import torch
from torch.nn.functional import conv3d, linear

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_visual_ops import patch_operands


class VisualOperands(unittest.TestCase):
    def setUp(self):
        self.x=torch.arange(1,4*512+1,dtype=torch.float32).reshape(4,1,2,16,16)/40
        self.w=torch.full((2,1,2,16,16),0.31)
        self.b=torch.tensor([0.76,-0.57])
        self.spans=(Span('img-A',0,2),Span('img-B',2,4))

    def apply(self,mode,strength,spans=None):
        values=(self.x,self.w,self.b)
        clean=[t.clone() for t in values]
        result=patch_operands(*values,mode=mode,strength=strength,
                              spans=self.spans if spans is None else spans)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(values,clean)))
        return result

    def test_fp16_operands(self):
        r=self.apply('patch_truncate_fp16',10)
        for given,used in zip((self.x,self.w,self.b),r[:3]):
            # All fixture values are normal at half precision.
            h=given.half().float()
            reference=torch.sign(h)*torch.exp2(torch.floor(torch.log2(h.abs())))
            self.assertEqual(used.dtype,torch.float16)
            self.assertTrue(torch.equal(used.float(),reference))
            self.assertNotEqual(given.data_ptr(),used.data_ptr())

    def test_asymmetric_conv_not_transposed(self):
        y=self.apply('patch_asymmetric',15)
        self.assertIs(y.weight,self.w)
        self.assertIs(y.bias,self.b)
        self.assertEqual(y.inputs.shape[-3:],(2,31,31))
        self.assertTrue(torch.equal(y.inputs[...,15:,15:],self.x))
        actual=conv3d(*y[:3],stride=(2,16,16))
        ref=(self.x[...,0,0].sum(dim=(1,2))[:,None]*0.31+self.b)
        self.assertEqual(tuple(actual.shape),(4,2,1,1,1))
        torch.testing.assert_close(actual.flatten(1),ref)

    def test_e4m3_rounding(self):
        self.x.view(-1)[:8]=torch.tensor([1,1.0625,1.125,1.1875,1.25,-1.1875,0.001953125,448])
        y=self.apply('patch_input_e4m3fn',3)
        self.assertEqual(y.inputs.view(-1)[:8].tolist(),[1.,1.,1.125,1.25,1.25,-1.25,2.**-9,448.])
        self.assertIs(y.weight,self.w)
        self.assertIs(y.bias,self.b)
        self.x[0]=1000
        with self.assertRaisesRegex(ValueError,'PATCH_NONFINITE'):
            self.apply('patch_input_e4m3fn',3)

    def test_inputs_in_single_image_only(self):
        for flat in (False,True):
            if flat:
                self.x,self.w=self.x.flatten(1),self.w.flatten(1)
            y=self.apply('image_previous',1)
            self.assertEqual(y.pairs,((0,1),(2,3)))
            self.assertTrue(torch.equal(y.inputs,self.x[[0,0,2,2]]))
            self.assertIs(y.weight,self.w)
            if flat:
                result=linear(*y[:3])
                self.assertTrue(torch.equal(result[0],result[1]))
                self.assertFalse(torch.equal(result[1],result[2]))
                with self.assertRaisesRegex(ValueError,'PATCH_DENSE_CONV'):
                    self.apply('patch_asymmetric',15)

    def test_no_predecessor_or_padding(self):
        y=self.apply('image_previous',1,[Span('A',0,1),Span('B',2,3)])
        self.assertEqual(y.pairs,())
        self.assertIs(y.inputs,self.x)
        partial=[Span('A',0,1),Span('B',2,4)]
        y=self.apply('image_previous',1,partial)
        self.assertEqual(y.pairs,((2,3),))
        self.assertTrue(torch.equal(y.inputs[1],self.x[1]))
        with self.assertRaisesRegex(ValueError,'PATCH_DENSE_CONV'):
            self.apply('patch_input_e4m3fn',3,partial)

    def test_reject_bad_scope(self):
        for s in ([], [Span('same',0,1),Span('same',2,4)],[Span('a',0,3),Span('b',2,4)],
                  [Span('x',0,5)]):
            with self.assertRaises(ValueError):
                self.apply('image_previous',1,s)
        for k,m in [('patch_asymmetric',16),('image_previous',True),('patch_truncate_fp16',11),
                    ('patch_input_e4m3fn',2),('unknown',3)]:
            with self.assertRaises(ValueError):
                self.apply(k,m)

class GridBinding(unittest.TestCase):
    def test_packed_then_sliced(self):
        from fault_injection.b3.service_visual_rows import patch_spans
        from fault_injection.b3.service_visual_ops import previous_patches
        batches=patch_spans(torch.tensor([[1,2,2],[1,1,1],[1,3,2]]),11)
        _,pairs=previous_patches(torch.arange(11).reshape(11,1),batches)
        self.assertEqual(pairs,((2,3),(9,10)))
        single=patch_spans([[2,3]],6,single_tile_call=True)
        self.assertEqual((single[0].start,single[0].stop),(0,6))

    def test_unknown_rows_do_not_create_pairs(self):
        from fault_injection.b3.service_visual_rows import patch_spans
        for grid,n in [([],1),([[1,0,2]],2),([[1,True,2]],2),([[2,2,2]],8),
                       ([[1,2,2]],5),([[1,2,2]],3),([[2,2]],4),
                       (torch.tensor([[1.,2.,2.]]),4)]:
            with self.assertRaises(ValueError):
                patch_spans(grid,n)
        with self.assertRaises(ValueError):
            patch_spans([[1,1],[1,2]],3,single_tile_call=True)
