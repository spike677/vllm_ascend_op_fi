"""Driver uses the V1 schedule fixture and actual cache adapter; only kernels are stand-ins."""
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fault_injection.b3.service_catalogue import CACHE_CONTRACTS, describe, model_contract
from fault_injection.b3.service_v41_rotary import DSA, ROPE
from fault_injection.b3.service_v41_cache import V41Cache
from test_squeeze_v1_19 import Runner
from test_v41_alias31 import AliasLayer


class Mixed(Runner):
    def _prepare_inputs(self,scheduler_output,num_scheduled_tokens):
        self.input_batch.num_prompt_tokens=np.array([4098,5])
        return super()._prepare_inputs(scheduler_output,num_scheduled_tokens)


class JointAdapter(unittest.TestCase):
    def setup_path(self,mode):
        self.r=Mixed()
        self.layer=AliasLayer()
        self.r.layer.forward=self.layer.compute
        self.p=Obj(num_scheduled_tokens={'decode':1,'chunk':3},total_num_scheduled_tokens=4,
                   scheduled_spec_decode_tokens={},scheduled_new_reqs=[],finished_req_ids=[])
        mods=patch.dict(sys.modules,{DSA:self.layer.ds,ROPE:Obj(get_full_cos_and_sin_dsa_for_layer=self.layer.tables)})
        mods.start()
        self.addCleanup(mods.stop)
        rule=next(c for c in CACHE_CONTRACTS.values() if c.mode==mode)
        self.live=V41Cache(self.r,self.layer.attn,None,rule,measure=True)
        self.live.operators=self.layer.ops
        self.live.attach()
        self.addCleanup(self.live.detach)

    def step(self,i):
        self.layer.swa.positions[-1]=i
        self.layer.swa.slot_mapping[-1,1]=i
        self.layer.swa.seq_lens[-1]=i+1
        self.r.execute_model(self.p)
        return self.live.report()

    def test_variant_identity(self):
        for name,c in CACHE_CONTRACTS.items():
            a=describe(name,'q4')
            b=describe(name,'v41')
            self.assertIs(model_contract(c,'q4'),c)
            self.assertEqual((a['semantic_version'],b['semantic_version']),
                             ('3.0.0','3.1.0') if c.mode=='tail_column' else ('2.0.0','2.1.0'))
            self.assertEqual(model_contract(c,'v41').relation,b['relation'])
            self.assertIn('联合',b['relation'])
            self.assertEqual(a['gain'],b['gain'])
            self.assertEqual(b['consumer'],'npu_sparse_flash_mla')
            self.assertNotEqual(a['invariant'],b['invariant'])

    def test_post_write_tail_is_joint_and_restored(self):
        self.setup_path('tail_column')
        for n in [7,8,9]:
            report=self.step(n)
            self.assertIsNone(report['first_failure'])
            self.assertTrue(torch.equal(self.layer.cache[6,n,0,448:],self.layer.cos[n,0,0]))
            self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4097,0,0]))
        self.assertEqual(report['joint_cache']['read_tail'],3)
        self.assertEqual(report['joint_cache']['restored_tail'],3)
        self.assertEqual(report['joint_cache']['changed'],3)
        self.assertGreater(report['joint_cache']['changed_features'],3)
        row,=report['examples']['2-multi']['detail']['metrics']['reads']
        self.assertEqual(row['before'],row['restored'])
        self.assertNotEqual(row['before'],row['during'])
        self.assertEqual(row['original_prefix'],row['preserved'])
        self.assertIsNone(row['key'])
        self.assertEqual(self.layer.reads,3)
        from joint_review36 import samples, wave
        self.assertEqual(wave(report,{})['counts']['restored_tail'],3)
        recipe=describe('b3.row41.kv_tail_corruption','v41')
        self.assertTrue(samples(recipe,report['examples']))
        row['key']='0'*64
        with self.assertRaisesRegex(ValueError,'TAIL_JOINT'):
            samples(recipe,report['examples'])

    def test_joint_tail(self):
        self.setup_path('key_post_int4')
        self.step(7)
        rpt=self.step(8)
        self.assertEqual(rpt['attempts']['hits'],1,rpt)
        self.assertEqual(rpt['joint_cache']['read_quantized'],1)
        self.assertEqual(self.live.spec.version,'2.1.0')
        self.assertTrue(torch.equal(self.layer.cache[4,1,0,448:],self.layer.cos[4097,0,0]))
        self.assertTrue((self.layer.cache[6,8,0,:448]==1).all())
        proof=rpt['examples']['2-multi']['detail']['metrics']
        self.assertEqual(proof['expected'],proof['cache_read'])
        self.assertEqual(proof['reads'][0]['written'],proof['reads'][0]['reference'])
        self.assertEqual((self.layer.launched,self.layer.rotated,self.layer.reads),(2,2,2))

    def test_three_steps_then_detach(self):
        self.setup_path('misdirect_k')
        for i in (7,8):
            self.assertEqual(self.step(i)['attempts']['hits'],0)
        rpt=self.step(9)
        self.assertEqual(rpt['attempts']['hits'],1,rpt)
        self.assertEqual(rpt['joint_cache']['read_misdirected'],1)
        self.assertEqual(rpt['swa_band']['checked'],3)
        self.assertEqual((self.layer.launched,self.layer.rotated,self.layer.reads),(3,3,3))
        self.live.detach()
        self.assertFalse(self.live.records)

    def test_early_alias_overwrite(self):
        self.setup_path('misdirect_k')
        self.step(7)
        self.step(8)
        self.layer.cache[6,7,0].zero_()
        rpt=self.step(9)
        self.assertEqual(rpt['first_failure'],'TEXT_JOINT_CHANGED')
        self.assertEqual(rpt['attempts']['hits'],0)
        self.assertEqual((self.layer.launched,self.layer.reads),(3,3))

    def test_replay_is_a_different_map(self):
        self.setup_path('key_post_int4')
        self.layer.swa.replay_block_table=self.layer.swa.block_table
        rpt=self.step(7)
        self.assertEqual(rpt['first_failure'],'TEXT_SWA_LAYOUT_OR_REPLAY')
        self.assertEqual(rpt['attempts']['hits'],0)
