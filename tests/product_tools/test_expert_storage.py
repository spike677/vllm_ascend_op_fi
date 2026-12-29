"""Pinned tensors only. The fixtures must never run a model or grant a write."""
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_projection_binding as bind
from fault_injection.b3.service_expert_storage import FIELDS, bound_footprint, footprint
from test_projection_manifest import model_fixture


def install(modify=lambda layer:None):
    runner,identity,digest,spec=model_fixture("v41",dummy=True)
    owner=runner.model.language_model.model.layers[0].mlp.experts.routed_experts
    modify(owner)
    batch=bind.BoundInventory(runner,identity,identity["boot"],digest,spec)
    return owner,batch,lambda: batch.view(runner,identity,identity["boot"])


def ep(layer):
    for p in ('w13','w2'):
        w=getattr(layer,p+'_weight')
        setattr(layer,p+'_weight_list',[t.clone() for t in w.unbind()])
        delattr(layer,p+'_weight')
        s='w13_weight_scale_fp32_list' if p=='w13' else 'w2_weight_scale_list'
        setattr(layer,s,[torch.ones(4,dtype=torch.float32) for _ in w])
    for p in ('w1','w2'):
        setattr(layer,'fused_'+p+'_scale_list',[torch.tensor([1],dtype=torch.int64) for _ in range(2)])
        setattr(layer,'fused_'+p+'_scale_bias',[torch.empty(0,dtype=torch.float32)])


class InstalledExpertFields(unittest.TestCase):
    def test_eplb_multiple_representations(self):
        layer,c,view=install(ep)
        with patch.object(torch.Tensor,'cpu',side_effect=AssertionError), \
             patch.object(torch.Tensor,'clone',side_effect=AssertionError):
            self.assertEqual(view()['referenced'],18)
            s=bound_footprint(c)
        self.assertEqual(len(set(FIELDS)),len(FIELDS))
        self.assertEqual(s['empty_bias_markers'],{'fused_w1_scale_bias':1,'fused_w2_scale_bias':1})
        self.assertFalse(s['executable'] or s['qualification_granted'] or s['actual_readers_proven'])
        self.assertEqual(s['weight_scale']['allocations'],8)
        self.assertEqual(s['weight_scale']['resident_bytes'],96)
        self.assertEqual({p['layer']for p in s['unresolved']},{1,2,3})
        layer.w13_weight_scale_fp32_list.reverse()
        with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
            view()
        self.assertTrue(c.revoked)

    def test_mega_deleted_bases_and_aliases(self):
        def mega(layer):
            for side in ('w13','w2'):
                base=side+'_weight'
                w=getattr(layer,base)
                delattr(layer,base)
                key='cann_mega_moe_'+base
                setattr(layer,key+'_list',[v.clone() for v in w])
                setattr(layer,key+'_scale_list',list(torch.ones((2,4),dtype=torch.int64).unbind()))
                setattr(layer,key.replace('_weight','_scale_bias')+'_list',
                        list(torch.ones((2,4),dtype=torch.float32).unbind()))
        layer,c,view=install(mega)
        self.assertIn(('experts',0),c.pins)
        s=bound_footprint(c)
        self.assertEqual(s['shared_backings'],4)
        self.assertEqual(s['weight_scale']['allocations'],2)
        self.assertEqual(s['weight_scale']['resident_bytes'],128)
        field=s['fields']['cann_mega_moe_w13_weight_scale_list']
        self.assertEqual(field['nonzero_offsets'],1)
        self.assertEqual(field['allocations'],1)
        layer.cann_mega_moe_w2_scale_bias_list[0]=layer.cann_mega_moe_w2_scale_bias_list[0].clone()
        with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
            view()

    def test_views_do_not_duplicate_weight_or_scale_storage(self):
        def populate(layer):
            layer.cann_mega_moe_w13_weight_list=list(layer.w13_weight.unbind())
            layer.fused_w1_scale=torch.ones((2,4),dtype=torch.int64)
            layer.cann_mega_moe_fused_w1_scale_list=list(layer.fused_w1_scale.unbind())
            layer.w13_weight_scale_fp32=torch.ones(8)
        layer,c,view=install(populate)
        s=bound_footprint(c)
        self.assertEqual(s['weight']['allocations'],8)
        self.assertEqual(s['weight_scale']['resident_bytes'],96)
        self.assertEqual(s['shared_backings'],2)
        self.assertEqual(s['fields']['w13_weight_scale_fp32']['backing_bytes'],32)
        layer.fused_w1_scale[0,1]=0
        with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
            view()

    def test_bad_list_and_bias_isolate_to_one_module(self):
        for name,value in [('w13_weight_scale_list',[]),
                           ('fused_w2_scale_bias',[torch.empty(0,dtype=torch.int64)]),
                           ('fused_w1_scale_bias',[torch.empty(1)[:0]]),
                           ('w2_weight_scale',[torch.empty(0)])]:
            _,c,view=install(lambda layer:setattr(layer,name,value))
            self.assertIn(('experts',0),c.rejected)
            self.assertEqual(view()['referenced'],17)
            self.assertNotIn(0,bound_footprint(c)['layers'])

    def test_scale_view_shared_across_roles(self):
        def populate(layer):
            layer.w2_weight_scale=layer.w13_weight.view(-1)
        _,cache,_=install(populate)
        for key in ('weight','weight_scale'):
            self.assertEqual(bound_footprint(cache)[key]['shared_with_other_roles'],1)

    def test_invalid_record_cannot_hide_duplicate_field(self):
        row=(0,'w13_weight','backing',32,'torch.int8',0)
        for rest in [row,(1,*row[1:3],64,*row[4:]),(1,row[1],None,*row[3:])]:
            with self.assertRaisesRegex(ValueError,'EXPERT_STORAGE'):
                footprint([row,rest])

    def test_oversize_not_truncated(self):
        m=1<<20
        report=footprint([(layer,field,(layer,field),n*m,d,0) for layer in range(40)
                          for field,n,d in [('w13_weight',128,'torch.int32'),('w2_weight',64,'torch.int32'),
                                            ('w13_weight_scale',1,'torch.int64'),('w2_weight_scale',4,'torch.int64')]])
        self.assertEqual(report['weight']['oversized'],80)
        self.assertEqual(report['weight']['rank_excess'],(7680-128)*m)
        self.assertEqual(report['weight_scale']['oversized'],40)
        self.assertEqual(report['weight_scale']['rank_excess'],196*m)


class Rebuild(unittest.TestCase):
    def test_real_layout_formula_small_shards(self):
        from tools.service_validation.expert_checkpoint import expert
        import numpy as np
        rng=np.random.default_rng(41)
        def fields(out,k,groups):
            return (rng.integers(-128,128,(out//2,k),dtype=np.int8),
                    rng.uniform(.1,2,(out,1)).astype('<f4'),rng.integers(0,32,(out,groups)).astype('<f4'))
        h,mid=64,128
        gate,up,down=fields(mid,h,1),fields(mid,h,1),fields(h,mid,16)
        for rank,table in enumerate(expert((gate,up,down),h,mid,2)):
            t=rank*32
            for j in range(64):
                for k in range(h):
                    self.assertEqual(table['w13_weight'][j//32,k//16,k%16,j%32],
                                     (gate if j<32 else up)[0][t+j%32,k])
                    if j<32:
                        self.assertEqual(table['w2_weight'][0,k//16,k%16,j],down[0][j,k+rank*64])
            s=np.array(table['w13_weight_scale'],dtype='<i8').reshape(-1)
            expected=np.concatenate([p[1][rank*64:(rank+1)*64] for p in (gate,up)]).reshape(-1)
            np.testing.assert_array_equal(s.view('<f4')[::2],expected)
            self.assertTrue(np.all(s.view('<i4')[1::2]==0))
            np.testing.assert_array_equal(table['w2_scale_bias'],down[2][:,8*rank:8*rank+8].sum(-1))

    def test_ambiguous_and_invalid_scales(self):
        from tools.service_validation.expert_checkpoint import unique,scale_words,packed_nz
        import numpy as np
        with self.assertRaisesRegex(ValueError,'DUPLICATE_FIELD'):
            unique([('x',1),('x',2)])
        for bad in (0,-1,float('inf'),float('nan')):
            with self.assertRaisesRegex(ValueError,'SCALE_DOMAIN'):
                scale_words(np.array([1,bad],dtype=np.float32))
        with self.assertRaisesRegex(ValueError,'PACKING'):
            packed_nz(np.ones((32,17),dtype='i1'))

class Encoding(unittest.TestCase):
    def test_word_and_lanes(self):
        from fault_injection.b3.service_expert_encoding import packed_i4_offset
        raw=torch.arange(256,dtype=torch.uint8)
        def shift(lane):
            signed=lane if lane<8 else lane-16
            return min(signed+6,7)%16
        for lo,hi in ((True,True),(True,False),(False,True),(False,False)):
            result=packed_i4_offset(raw,gain=6,lanes=torch.tensor([lo,hi]).expand(len(raw),2))
            self.assertEqual(result.tolist(),[(shift(i%16) if lo else i%16)+
                                                 (shift(i//16) if hi else i//16)*16 for i in range(256)])
        self.assertEqual(raw.tolist(),list(range(256)))
        for gain in (0,16,96,6.,True):
            with self.assertRaises(ValueError):
                packed_i4_offset(raw,gain=gain)

    def test_bit_encoding_and_domains(self):
        from fault_injection.b3.service_expert_encoding import scale_floats, scale_words, peak_target
        from tools.service_validation.expert_checkpoint import scale_words as independent
        values=torch.tensor([[1.,2.,.25,.5],[.5,.75,.125,.25]])
        words=scale_words(values)
        self.assertEqual(words.tolist(),independent(values.numpy()).tolist())
        self.assertTrue(torch.equal(scale_floats(words),values))
        peer=torch.tensor([[3.,.5],[1.5,.25]])
        new=peak_target(values,peer,gate_up=True,gain=64)
        self.assertEqual(new.tolist(),[[192.,192.,32.,32.],[96.,96.,16.,16.]])
        self.assertEqual(scale_words(new).tolist(),independent(new.numpy()).tolist())
        self.assertNotEqual((words*64).tolist(),scale_words(new).tolist())
        with self.assertRaisesRegex(ValueError,'DOMAIN'):
            peak_target(values,peer*.5,gate_up=True,gain=64)
        down=values.unsqueeze(1)
        self.assertEqual(peak_target(down,torch.tensor([[2.],[1.]]),gate_up=False,gain=64).shape,down.shape)

    def test_bad_word_patterns(self):
        from fault_injection.b3.service_expert_encoding import scale_floats,peak_target
        for bad in (0,-1,1<<32,0x7f800000,0x7ff00001,0x80000001):
            with self.assertRaises(ValueError):
                scale_floats(torch.tensor([bad]))
        with self.assertRaisesRegex(ValueError,'RANGE'):
            peak_target(torch.ones(1,2),torch.full((1,2),1e38),gate_up=True,gain=64)

    def test_exact_old_i8_gain(self):
        from fault_injection.b3.primitives import weight_requant
        self.assertEqual(weight_requant(torch.arange(-128,128,dtype=torch.int16).to(torch.int8)).tolist(),
                         [min(x+96,127) for x in range(-128,128)])
