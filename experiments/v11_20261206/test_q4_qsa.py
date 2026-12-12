import unittest
from unittest.mock import Mock
from types import SimpleNamespace as NS
import torch
from fault_injection.b3.q4_qsa import QSA,slots_for,view,digest,READERS


class TestQSA(unittest.TestCase):
    def setUp(self):
        self.n=2051
        n=self.n
        self.r=NS(recipe=dict(component='key'),owner='x',generation=2,in_step=True,sequence=7,
                  state_scheduled={'req':n},request_ids=['req'],effect_changes=Mock(),
                  state_events=[],counts=torch.zeros(1,3,dtype=torch.long),failure=None,daily_suspended=False)
        self.idx=NS(raw_key_cache=NS(key_cache=torch.ones(2,4,1,128),rope_position_cache=None),
            compressed_key_cache=NS(kv_cache=torch.ones(18,32,1,128)))
        self.out=torch.ones(n,515,dtype=torch.int32)
        self.out[-1,-3:]=torch.arange(n-3,n)
        self.obj=NS(indexer=self.idx,topk_indices_buffer=self.out)
        self.kv=(torch.ones(18,128,4),torch.ones(18,128,4))
        self.blocks=torch.arange(1,18)[None,:]

    def metadata(self,n,first):
        positions=torch.arange(first,first+n)
        raw=NS(num_actual_tokens=n,logical_positions=positions,token_to_req=torch.zeros(n,dtype=torch.int32),
            block_table=self.blocks,slot_mapping=torch.where(torch.arange(n)>=n-4,4+positions%4,-1))
        cmp=NS(slot_mapping=torch.where(positions%4==3,positions//4+32,-1),block_table=self.blocks)
        return raw,cmp

    def step(self,c,n,pos):
        raw,cmp=self.metadata(n,pos)
        self.r.state_scheduled['req']=n
        c.invoke(Mock(),'_update_and_compress',None,None,raw,cmp)
        if c.mode=='raw' and n>1:return
        c.invoke(Mock(return_value=self.out[:n]),'_select',None,cmp,self.out)
        keys=torch.ones(n,4)
        slots=raw.logical_positions+128
        c.invoke(Mock(),'do_kv_cache_update',self.obj,keys,keys,self.kv,slots)
        meta=NS(block_table=self.blocks,num_actual_tokens=n,slot_mapping=slots)
        c.invoke(Mock(return_value=keys),'_dispatch_qsa',self.obj,None,self.kv,meta,keys,
                 raw.token_to_req,raw.logical_positions,None)

    def test_join(self):
        for mode in READERS:
            with self.subTest(mode=mode):
                self.setUp()
                self.r.recipe['component']=mode
                c=QSA(self.r,self.obj)
                self.step(c,self.n,0)
                if mode=='raw':
                    self.assertEqual(self.r.counts.tolist(),[[1,0,0]])
                    self.r.sequence+=1
                    self.step(c,1,self.n)
                self.assertFalse(self.r.failure,self.r.failure)
                self.assertEqual(self.r.counts.tolist(),[[1,1,0]])
                self.assertEqual(self.r.state_events[0]['reader'],READERS[mode])

    def test_refuse_bad_mapping(self):
        with self.assertRaises(ValueError):slots_for([0,2],[1,1],2)
        with self.assertRaises(ValueError):view(self.kv[0],0)
        with self.assertRaises(ValueError):view(self.kv[0],128*18)
        self.out[-1,-1]=-1
        self.step(QSA(self.r,self.obj),self.n,0)
        self.assertIn('NOT_SELECTED',self.r.failure)
        self.assertEqual(self.r.counts.tolist(),[[0,0,1]])

    def test_raw_recycled_slot(self):
        self.r.recipe['component']='raw'
        c=QSA(self.r,self.obj)
        self.step(c,self.n,0)
        self.idx.raw_key_cache.key_cache.fill_(3)
        self.r.sequence+=1
        self.step(c,1,self.n)
        self.assertIn('RING_REUSED',self.r.failure)
        self.assertEqual(self.r.counts.tolist(),[[1,0,1]])
