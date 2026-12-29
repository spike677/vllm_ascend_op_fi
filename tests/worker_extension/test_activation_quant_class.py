import unittest
import torch
from fault_injection.engines.activation_quant import quantize, transform


class ActivationQuant(unittest.TestCase):
    def test_scalar_reference_rounding_clipping_and_dequantization(self):
        x = torch.tensor([[-2.5, -1.5, -.5, .5, 1.5, 2.5, 200.], [3., -3., .3, -.3, 0., 40., -40.]])
        s = torch.tensor([1., .25])
        import math
        for rounding, fn in [('nearest_even', round), ('trunc', math.trunc)]:
            q, y, info = quantize(x, s, rounding=rounding)
            expected = torch.tensor([[max(-127, min(127, fn(float(v)/float(s[i])))) for v in row] for i, row in enumerate(x)], dtype=torch.int8)
            self.assertTrue(torch.equal(q, expected))
            self.assertTrue(torch.equal(y, expected.float()*s[:, None]))
            self.assertEqual(info['clipped_elements'], 3)

    def test_real_saturation_is_not_dequant_multiplier_only(self):
        x = torch.tensor([[127., 100., -127., .25]])
        original = x.clone();scale = torch.tensor([1.]);before = scale.clone()
        q, s, info, y = transform(x, scale, variant='saturation', scale_multiplier=.5)
        self.assertEqual(q.tolist(), [[127, 127, -127, 0]])
        self.assertEqual(info['clipped_elements'], 3)
        self.assertTrue(torch.equal(x, original));self.assertTrue(torch.equal(scale, before))
        self.assertFalse(torch.equal(q.float(), x.round().clamp(-127, 127)))
        self.assertTrue(torch.equal(y, q.float()*s[:, None]))

    def test_trunc_only_changes_rounding_and_keeps_original_scale(self):
        x=torch.tensor([[1.9,-1.9,.5,-.5]]);s=torch.ones(1)
        q,new_s,info,y=transform(x,s,variant='rounding_trunc')
        self.assertIs(new_s,s);self.assertEqual(q.tolist(),[[1,-1,0,0]])
        self.assertEqual(info['clipped_elements'],0)

    def test_invalid_inputs_fail_before_quantization(self):
        x=torch.ones(2,4);s=torch.ones(2)
        for scale in (torch.zeros(2),torch.tensor([1.,float('inf')]),torch.ones(4),torch.ones(2,dtype=torch.int8)):
            with self.assertRaises(ValueError):quantize(x,scale,rounding='trunc')
        for kw in ({'qmin':1,'qmax':0},{'qmin':-129},{'rounding':'global_replace'}):
            with self.assertRaises(ValueError):quantize(x,s,**dict({'rounding':'trunc'},**kw))
        for bad in (float('nan'),float('inf')):
            y=x.clone();y[0,0]=bad
            with self.assertRaises(ValueError):quantize(y,s,rounding='trunc')

    def test_variants_cannot_silently_change_semantics(self):
        x=torch.ones(1,2);s=torch.ones(1)
        for kw in ({'variant':'rowscale'},{'variant':'rounding_trunc','scale_multiplier':.5},{'variant':'saturation','scale_multiplier':1},{'variant':'saturation','scale_multiplier':True}):
            with self.assertRaises(ValueError):transform(x,s,**kw)


if __name__=='__main__':unittest.main()
