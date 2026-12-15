"""CPU-only V1 fixture joins the actual rotation, scatter and attention wrappers."""
import sys
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch
from torch import nn

from fault_injection.b3.service_catalogue import TEXT_MODES
from fault_injection.b3.service_v41_rotary import DSA,ROPE,V41Rotary
from test_squeeze_v1_19 import Runner


class Layer:
    case=None
    multistream_dsv4_dsa_overlap=False

    def __init__(self):
        self.rotated=0
        self.reads=0
        self.cos=torch.arange(4101).remainder(17).view(-1,1,1,1).expand(-1,1,1,64).bfloat16()
        self.sin=-self.cos
        self.ops=Obj(inplace_partial_rotary_mul=self.rotate,npu_sparse_flash_mla=self.mla)
        self.ds=Obj(scatter_cache_sk=self.scatter)
        self.cache=torch.zeros(7,128,1,512,dtype=torch.bfloat16)
        self.attn=nn.Module()
        self.attn.window_size=128
        self.attn.v41_impl=self
        self.attn.packed_cache_ops=None
        self.attn.rotary_emb=Obj(layername='swa')
        self.attn.dsa_attn=Obj(swa_cache_layer=Obj(kv_cache=[self.cache]))
        table=torch.zeros(2,33,dtype=torch.int32)
        table[0,31:33]=torch.tensor([2,4])
        table[1,0]=6
        self.swa=Obj(num_actual_tokens=4,num_reqs=2,storage_block_size=128,replay_block_table=None,
                     replay_seq_lens=None,ori_mask_mode=4,ori_win_left=127,ori_win_right=0,
                     ori_sparse_indices=None,ori_topk_length=None,
                     query_start_loc=torch.tensor([0,3,4]),positions=torch.tensor([4095,4096,4097,7]),
                     seq_lens=torch.tensor([4098,8]),block_table=table,
                     slot_mapping=torch.tensor([[2,127],[4,0],[4,1],[6,7]]))

    def tables(self,name):
        assert name=='swa'
        return self.cos,self.sin

    def rotate(self,value,cos,sin,**kw):
        self.rotated+=1
        value[...,448:].copy_(cos)
        return value

    def scatter(self,cache,idx,values):
        if self.case!='silent_discard':
            cache[idx[:,0],idx[:,1],0]=values

    def mla(self,q,**kw):
        self.reads+=1
        if self.case=='error':
            raise RuntimeError('reader')
        return q+1,None

    def _prepare_inputs_and_caches(self,attn,hidden_states,metadata,metadata_by_prefix):
        result=torch.ones(4,1,1,512,dtype=torch.bfloat16)
        co,si=metadata.rope('swa',4)
        self.ops.inplace_partial_rotary_mul(result,co,si,rotary_mode='interleave',partial_slice=[448,512])
        self.ds.scatter_cache_sk(self.cache,self.swa.slot_mapping,result[:,0,0])
        return result[:,0]

    def _forward_attention(self,attn,q,metadata,compressed_indices):
        if self.case=='bypass':
            return q
        swa=metadata.swa
        if self.case=='page_drift':
            swa.block_table[0,31]=3
        return self.ops.npu_sparse_flash_mla(q,ori_mask_mode=4,ori_win_left=128 if self.case=='mask_drift' else 127,
            ori_win_right=0,ori_sparse_indices=None,ori_topk_length=None,ori_kv=self.cache if self.case!='copy' else self.cache.clone(),
            cmp_ratio=0,layout_kv='PA_BBND',ori_block_table=swa.block_table,cu_seqlens_q=swa.query_start_loc,
            seqused_ori_kv=swa.seq_lens)[0]

    def compute(self,x):
        pair=(self.cos[self.swa.positions], self.sin[self.swa.positions])
        self.original=pair
        meta=Obj(swa=self.swa,rope=lambda *a:pair)
        q=self._prepare_inputs_and_caches(self.attn,x,meta,None)
        return self._forward_attention(self.attn,q,meta,None)


class SWAChain(unittest.TestCase):
    def setUp(self):
        self.r=Runner()
        self.layer=Layer()
        self.r.layer.forward=self.layer.compute
        self.p=Obj(num_scheduled_tokens={'decode':1,'chunk':3},total_num_scheduled_tokens=4,
                   scheduled_spec_decode_tokens={})
        mods=patch.dict(sys.modules,{DSA:self.layer.ds,ROPE:Obj(get_full_cos_and_sin_dsa_for_layer=self.layer.tables)})
        mods.start()
        self.addCleanup(mods.stop)
        self.live=V41Rotary(self.r,self.layer.attn,None,TEXT_MODES['position_clip'],measure=True)
        self.live.operators=self.layer.ops
        self.live.attach()
        self.addCleanup(self.live.detach)

    def test_alias_true_publish_and_restore(self):
        for _ in range(2):
            self.r.execute_model(self.p)
            self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4095,0,0]))
            self.assertTrue(torch.equal(self.layer.original[0][2],self.layer.cos[4097]))
        report=self.live.report()
        self.assertEqual(report['attempts']['hits'],2)
        self.assertEqual(report['readers'],4)
        detail=report['examples']['2-multi']['detail']['metrics']
        self.assertEqual(detail['mapping'],[[4095,4095,2,127],[4096,4095,4,0],[4097,4095,4,1],[7,7,6,7]])
        self.live.detach()
        self.r.execute_model(self.p)
        self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4097,0,0]))

    def test_unproven_reader_no_credit(self):
        for i,case in enumerate(('copy','silent_discard','bypass'),1):
            self.layer.case=case
            self.layer.cache.zero_()
            self.r.execute_model(self.p)
            self.assertEqual(self.live.report()['attempts']['hits'],0)
            self.assertEqual(self.live.report()['attempts']['failed'],i)
        self.assertEqual(self.layer.rotated,3)

    def test_live_call_band(self):
        self.layer.swa.block_table[0,30]=6
        self.r.execute_model(self.p)
        proof=self.live.report()['swa_band']
        self.assertEqual((proof['checked'],proof['expired_aliases']),(1,1))
        self.assertEqual(proof['sample']['writer'],[1,0])
        for k in ('mask_drift','page_drift'):
            self.layer.case=k
            self.r.execute_model(self.p)
        self.assertEqual(self.live.report()['swa_band']['checked'],1)
        self.assertEqual(self.live.report()['attempts']['failed'],2)

    def test_no_mla_replay(self):
        self.layer.case='error'
        with self.assertRaisesRegex(RuntimeError,'reader'):
            self.r.execute_model(self.p)
        self.assertEqual(self.layer.reads,1)
        self.assertIsNone(self.live.pending)
        self.assertEqual(self.live.report()['attempts']['hits'],0)
