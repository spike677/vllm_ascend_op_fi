"""Join the real alias, scheduling, SWA mapping and MLA hooks on CPU."""
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.service_catalogue import CONTRACTS, ALIAS_NAME
from fault_injection.b3.service_v41_rotary import DSA, ROPE
from fault_injection.b3.service_v41_alias import V41Alias
from test_squeeze_v1_19 import Runner
from test_swa_reader24 import Layer


class AliasLayer(Layer):
    def __init__(self):
        super().__init__()
        self.attn.kv_norm=torch.nn.Identity()
        self.ops.npu_scatter_nd_update_sk=self.publish
        self.launched=0

    def rotate(self,value,*args,**kw):
        result=super().rotate(value,*args,**kw)
        if self.case=='overwrite':
            value[...,0]=0
        return result

    def publish(self,cache,idx,updates):
        self.launched+=1
        if self.case!='silent_discard':
            cache[idx[:,0],idx[:,1]]=updates

    def scatter(self,cache,idx,values):
        self.ops.npu_scatter_nd_update_sk(cache.squeeze(-2),idx[:len(values)],values)

    def _prepare_inputs_and_caches(self,attn,hidden_states,metadata,metadata_by_prefix):
        value=attn.kv_norm(torch.ones(4,512,dtype=torch.bfloat16)).view(-1,1,1,512)
        co,si=metadata.rope('swa',4)
        if self.case=='wrong_writer':
            value=value.clone()
        self.ops.inplace_partial_rotary_mul(value,co,si,rotary_mode='interleave',partial_slice=[448,512])
        self.ds.scatter_cache_sk(self.cache,self.swa.slot_mapping,value[:,0,0])
        return value[:,0]


class SWAAliasTest(unittest.TestCase):
    def setUp(self):
        self.r=Runner()
        self.layer=AliasLayer()
        self.r.layer.forward=self.layer.compute
        self.p=Obj(num_scheduled_tokens={'decode':1,'chunk':3},total_num_scheduled_tokens=4,
                   scheduled_spec_decode_tokens={})
        mods=patch.dict(sys.modules,{DSA:self.layer.ds,ROPE:Obj(get_full_cos_and_sin_dsa_for_layer=self.layer.tables)})
        mods.start()
        self.addCleanup(mods.stop)
        self.live=V41Alias(self.r,self.layer.attn,None,CONTRACTS[ALIAS_NAME],measure=True)
        self.live.operators=self.layer.ops
        self.live.attach()
        self.addCleanup(self.live.detach)

    def test_continuous_update_origin_and_mla(self):
        for _ in range(2):
            self.r.execute_model(self.p)
            self.assertTrue((self.layer.cache[4,1,0]==1).all())
        report=self.live.report()
        self.assertEqual(report['attempts']['hits'],2,report)
        self.assertEqual(report['swa_band']['checked'],2)
        self.assertEqual(self.layer.rotated,2)
        self.assertEqual(self.layer.launched,2)
        self.assertEqual(self.layer.reads,2)
        proof=report['examples']['2-multi']['detail']['metrics']
        self.assertNotEqual(proof['writer'],proof['original'])
        self.assertEqual(proof['original'],proof['updates'])
        self.assertEqual(proof['updates'],proof['cache_read'])
        self.live.detach()
        self.r.execute_model(self.p)
        self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4097,0,0]))

    def test_reader_throws_once(self):
        self.layer.case='error'
        with self.assertRaisesRegex(RuntimeError,'reader'):
            self.r.execute_model(self.p)
        self.assertEqual((self.layer.rotated,self.layer.launched,self.layer.reads),(1,1,1))
        self.assertIsNone(self.live.pending)
        self.assertEqual(self.live.report()['attempts']['hits'],0)

    def failed(self,case):
        self.layer.case=case
        self.r.execute_model(self.p)
        self.assertEqual(self.live.report()['attempts']['hits'],0)
        self.assertEqual(self.live.report()['attempts']['failed'],1)
        self.assertEqual((self.layer.rotated,self.layer.launched),(1,1))

    def test_discard(self):
        self.failed('silent_discard')

    def test_changed_unrelated_component(self):
        self.failed('overwrite')

    def test_producer_clone(self):
        self.failed('wrong_writer')
        self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4097,0,0]))

    def test_copy_not_original_reader(self):
        self.failed('copy')

    def test_page_drift(self):
        self.failed('page_drift')
