"""Post-load references use small ordinary host tensors. No write grant."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.service_expert_w8 import describe, scope, targets
from fault_injection.b3.service_projection_binding import tensors, slot_layout
from fault_injection.b3.service_catalogue import CONTRACTS


def pin(obj):
    return NS(role='experts',pointers=[(k,x,slot_layout(k,x)) for k,x in tensors(obj,True)])


def fixture(style='stack',fused=True):
    row=NS()
    for alias,role,h,c in [('w1','w13',8,6),('w2','w2',3,8)]:
        wt=torch.arange(2*h*c,dtype=torch.int8).view(2,h,c)
        base=torch.arange(1,1+2*c,dtype=torch.bfloat16).view(2,c)
        setattr(row,role+'_weight_offset',torch.zeros_like(base))
        if fused:
            words=base.float().view(torch.int32).long().flatten()
            setattr(row,'fused_'+alias+'_scale_bias',[torch.empty(0)])
        if style=='list':
            setattr(row,role+'_weight_list',[v.clone() for v in wt])
            if role=='w13':
                row.w13_weight_scale_fp32_list=[v.float() for v in base]
            else:
                row.w2_weight_scale_list=[v.clone() for v in base]
            if fused:
                setattr(row,'fused_'+alias+'_scale_list',[v.clone() for v in words.view(2,-1)])
        else:
            setattr(row,role+'_weight',wt)
            setattr(row,role+'_weight_scale',base)
            if role=='w13' and style!='mega':
                row.w13_weight_scale_fp32=base.float()
            if fused:
                setattr(row,'fused_'+alias+'_scale',words)
            if style=='mega':
                setattr(row,'cann_mega_moe_'+role+'_weight_list',list(wt.unbind()))
                setattr(row,'cann_mega_moe_fused_'+alias+'_scale_list',list(words.view(2,c).unbind()))
    return row


GAIN=CONTRACTS['b3.row21.weight_scale_corruption'].gain


class Projection(unittest.TestCase):
    def test_split_peak_and_original_storage(self):
        for style in ('stack','list','mega'):
            obj=fixture(style)
            gate,down=describe(pin(obj))
            fields=dict(tensors(obj,True))
            before={k:v.clone() for k,v in fields.items()}
            a=targets(gate,fields,gain=GAIN)
            b=targets(down,fields,gain=GAIN)
            self.assertEqual(set(a)|set(b),set(gate.scales()+down.scales()))
            def flatten(keys,result):
                return torch.cat([result[k].flatten() for k in keys])
            # Recompute from the known logical columns, independently of peak_target.
            x=torch.tensor([3,6,9,12],dtype=torch.float32).repeat_interleave(3)*GAIN
            y=torch.tensor([8,16],dtype=torch.float32).repeat_interleave(8)*GAIN
            for group,result,expected in ((gate,a,x),(down,b,y)):
                if group.base:
                    self.assertTrue(torch.equal(flatten(group.base,result),expected.bfloat16()))
                if group.mirror:
                    self.assertTrue(torch.equal(flatten(group.mirror,result),expected))
                self.assertTrue(torch.equal(flatten(group.fused,result),expected.view(torch.int32).long()))
            self.assertTrue(all(torch.equal(before[k],v) for k,v in fields.items()))

    def test_live_representations_must_agree(self):
        for style in ('list','stack','mega'):
            obj=fixture(style)
            gate,_=describe(pin(obj))
            fields=dict(tensors(obj,True))
            fields[gate.fused[-1]].view(-1)[-1]+=1
            with self.assertRaisesRegex(ValueError,'DERIVED_WORDS'):
                targets(gate,fields,gain=GAIN)
        obj=fixture()
        obj.w13_weight_scale_fp32[0,0]+=1
        with self.assertRaisesRegex(ValueError,'DERIVED_FP32'):
            targets(describe(pin(obj))[0],dict(tensors(obj,True)),gain=GAIN)

    def test_mismatched_slot_spans_and_flattened_host_image(self):
        for style in ('list','stack','mega'):
            obj=fixture(style)
            gate,_=describe(pin(obj))
            fields=dict(tensors(obj,True))
            if style=='list':
                keys=gate.fused
                fields[keys[0]],fields[keys[1]]=torch.cat([fields[k] for k in keys]).split([5,7])
            else:
                fields[gate.base[0]]=fields[gate.base[0]].flatten()
            with self.assertRaisesRegex(ValueError,'W8_SCALE_SHAPE'):
                targets(gate,fields,gain=GAIN)

    def test_branch_and_slot_equality(self):
        for style in ('stack','mega','list'):
            obj=fixture(style)
            gate,_=describe(pin(obj))
            fields=dict(tensors(obj,True))
            w,s=gate.readers(fused=True,mega=style!='stack')
            weights,scales=[[fields[k] for k in keys] for keys in (w,s)]
            gate.check_arguments(fields,weights,scales,fused=True,mega=style!='stack')
            wrong=list(reversed(scales)) if len(s)>1 else [scales[0].clone()]
            with self.assertRaisesRegex(ValueError,'OPERAND'):
                gate.check_arguments(fields,weights,wrong,fused=True,mega=style!='stack')
        gate,_=describe(pin(fixture('stack',False)))
        self.assertEqual(gate.readers(fused=False)[1],('w13_weight_scale_fp32',))
        with self.assertRaisesRegex(ValueError,'READER_MISSING'):
            gate.readers(fused=True)

    def test_no_independent_mega_copy_or_cross_role_alias(self):
        obj=fixture('mega')
        obj.cann_mega_moe_fused_w1_scale_list[0]=obj.cann_mega_moe_fused_w1_scale_list[0].clone()
        with self.assertRaisesRegex(ValueError,'SLOT_ALIAS'):
            describe(pin(obj))
        obj=fixture()
        obj.w2_weight_offset=obj.w2_weight_scale
        with self.assertRaisesRegex(ValueError,'PROTECTED_ALIAS'):
            describe(pin(obj))
        obj=fixture('list')
        obj.w13_weight_list[1]=obj.w13_weight_list[0]
        with self.assertRaisesRegex(ValueError,'STORAGE'):
            describe(pin(obj))

    def test_read_only_counts_no_copies_or_fallback(self):
        key=('experts',3)
        for style,n in [('mega',4),('stack',5),('list',8)]:
            obj=fixture(style)
            cache=NS(logical=[key],aliases={key:{key}},pins={key:pin(obj)})
            with patch.object(torch.Tensor,'cpu',side_effect=AssertionError), \
                    patch.object(torch.Tensor,'clone',side_effect=AssertionError):
                proof=scope(cache)
            self.assertFalse(proof['issues'])
            self.assertEqual(proof['weight_scale']['objects'],n)
            self.assertFalse(proof['executable'])
            cache.aliases[key].add(('experts',4))
            self.assertTrue(scope(cache)['issues'])
