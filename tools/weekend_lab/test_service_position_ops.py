import unittest

import torch
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_position_ops import logical_rows, rotary_operand, normalized_operand


class Position(unittest.TestCase):
    def test_absolute_boundaries_padding_interleaving(self):
        cache=torch.arange(4100).unsqueeze(1).bitwise_right_shift(torch.arange(14)).bitwise_and(1).float()
        # Two sequences start mid-prompt, followed by decode. Padding is intentionally non-indexable.
        p=torch.tensor([4095,4096,4097,-50,0,1,1537,-20])
        runs=[Span('a',0,3),Span('b',4,6),Span('c',6,7)]
        for positions in (p,p.expand(3,-1)):
            table=cache[positions.clamp_min(0)].bfloat16()
            before=table.clone()
            for mode,source in [('position_clip',[4095,4095,4095,-50,0,1,1537,-20]),
                                ('wrong_row_4096',[4095,0,1,-50,0,1,1537,-20]),
                                ('previous_position',[4094,4095,4096,-50,0,0,1536,-20])]:
                actual,indices=rotary_operand(table,cache,positions,runs,mode)
                expected=torch.tensor(source).expand_as(positions)
                self.assertTrue(torch.equal(indices,expected))
                self.assertTrue(torch.equal(actual,cache[expected.clamp_min(0)].bfloat16()))
                self.assertTrue(torch.equal(before,table))
                self.assertNotEqual(actual.data_ptr(),table.data_ptr())

    def test_unknown_geometry_and_stale_source(self):
        runs=[Span('i',0,2)]
        for p in [torch.tensor([-1,0]),torch.tensor([1,3]),torch.tensor([2,3]),
                  torch.tensor([[0,1],[1,2],[0,1]])]:
            with self.assertRaises(ValueError):
                logical_rows(p,runs,3,'previous_position')
        with self.assertRaisesRegex(ValueError,'POSITION_SOURCE'):
            rotary_operand(torch.ones(2,8).bfloat16(),torch.zeros(3,8),torch.tensor([0,1]),runs,'position_clip')

    def test_variance_inside_denominator_and_gain(self):
        x=torch.arange(96).reshape(6,2,8).bfloat16()
        x[1]=torch.full((2,8),0.001)
        gamma=torch.linspace(-.5,.5,8).bfloat16()
        y=torch.full_like(x,7)
        parts=[Span('a',0,2),Span('b',4,6)]
        boosted=normalized_operand(y,parts,'norm_output')
        self.assertTrue((boosted[0]==7*256).all())
        self.assertTrue((boosted[2:4]==7).all())
        for mode,gain in [('variance_over',64),('variance_under',1/64)]:
            actual=normalized_operand(y,parts,mode,x=x,gamma=gamma,epsilon=1e-5,weight_offset=1)
            ref=x.double()*(gamma.double()+1)/torch.sqrt(gain*x.double().square().mean(-1,keepdim=True)+1e-5)
            ref[2:4]=7
            self.assertTrue(torch.equal(actual,ref.bfloat16()))
            self.assertTrue((y==7).all())
            self.assertFalse(torch.equal(actual[1],(y[1]/gain**.5).bfloat16()))

    def test_norm_refuses_wrong_axis_or_overlapping_slots(self):
        y=torch.ones((4,8),dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            normalized_operand(y,[Span('a',0,2),Span('b',1,4)],'norm_output')
        with self.assertRaises(ValueError):
            normalized_operand(y,[Span('a',0,2)],'variance_over',x=y,gamma=y[0,:2],epsilon=1e-5)
