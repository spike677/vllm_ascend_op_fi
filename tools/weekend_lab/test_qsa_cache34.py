"""Exercise both store paths and the real adapter, with CPU stand-ins for kernels."""
from types import SimpleNamespace as Obj
from unittest.mock import patch
import sys
import unittest

import torch

from fault_injection.b3 import service_qsa_cache as qsa
from fault_injection.b3.service_catalogue import CACHE_CONTRACTS


class MainAdapter(unittest.TestCase):
    def setup_path(self,mode,dim=16):
        self.stores=self.reads=0
        self.read_snapshots=[]
        self.dim=dim
        self.kv=tuple(torch.zeros(3,128,1,dim,dtype=torch.bfloat16) for _ in range(2))
        self.owner=Obj(impl=Obj(),kv_cache=self.kv,indexer=Obj(raw_key_cache=Obj(prefix='side')),layer_name='main')
        model=Obj(get_submodule=lambda _:self.owner)
        spec=next(c for c in CACHE_CONTRACTS.values() if c.mode==mode)
        if mode=='tail_column' and dim==16:
            from dataclasses import replace
            spec=replace(spec,gain=2)
        modules={qsa.QSA:Obj(get_forward_context=lambda:Obj(attn_metadata=self.ctx)),qsa.LI:Obj(),qsa.GBSA:Obj()}
        with patch.dict(sys.modules,modules):
            self.h=qsa.QsaCache(Obj(model=model),self.owner,None,spec,measure=True)

    def step(self,n,*,packed=False,direct=False,bad_page=False,bad_map=False,no_read=False,pad=-1):
        h=self.h
        seq='live'
        mapping=torch.tensor([128+n,pad])
        self.ctx={'main':Obj(num_actual_tokens=1,block_table=torch.tensor([[1]]),slot_mapping=mapping),
                  'side':Obj(num_actual_tokens=1,token_to_req=torch.tensor([0]),
                             logical_positions=torch.tensor([n]),seq_lens=torch.tensor([n+1]))}
        key=torch.arange(-self.dim//2,self.dim//2,dtype=torch.bfloat16).reshape(1,1,self.dim).repeat(2,1,1)+n
        value=key.neg()
        marker=object()

        def store(k,v,slots):
            self.stores+=1
            i=int(slots[0])%128
            self.kv[0][1,i].copy_(k[0].reshape(1,-1))
            self.kv[1][1,i].copy_(v[0].reshape(1,-1))
            return marker

        def gbsa(q,k,v,ind,num,bl,**kw):
            self.reads+=1
            self.read_snapshots.append((k.clone(),v.clone()))
            return kw.get('out',q.clone()),None

        def original():
            if packed:
                z=h.packed(lambda **kw:store(kw['key'],kw['value'],kw['slot_mapping']),
                           key=key.flatten(1),value=value.flatten(1),key_cache=self.kv[0],
                           value_cache=self.kv[1],slot_mapping=mapping,source_row_map=0 if bad_map else None)
            else:
                z=h.independent(lambda layer,k,v,caches,slots:store(k,v,slots),
                                self.owner,key,value,self.kv,mapping)
            self.assertIs(z,marker)
            if not no_read:
                q=torch.ones_like(key[:1])
                count=(n+1)//4
                args=dict(layout_q='TND',layout_kv='PA_BBND',layout_sparse_pattern=4,mask_mode=1,
                          residual_block_mode=1,quant_mode=0,block_table=torch.tensor([[2 if bad_page else 1]]),
                          seqused_kv=torch.tensor([n+1]),cu_seqlens_q=torch.tensor([0,1]))
                if direct:
                    args['out']=torch.empty_like(q)
                got=h.read(gbsa,q,*self.kv,torch.arange(count).reshape(1,1,count),
                           torch.tensor([[count]]),[1,4],**args)
                if direct:
                    self.assertIs(got[0],args['out'])
            return marker

        def execute(_):
            h.frame=({'status':'OBSERVED','token_row_status':'OBSERVED','request_ids':[seq],
                      'request_to_state_slot':{seq:0},'token_row_ranges':{seq:(0,1)}},{seq:1})
            h.steps+=1
            return h.run(original)
        self.assertIs(h.execute(execute,Obj(finished_req_ids=[],scheduled_new_reqs=[])),marker)
        self.assertTrue(torch.equal(self.kv[1][1,n],value[0]))
        self.assertEqual(mapping.tolist(),[128+n,pad])
        self.assertIsNone(h.thread)
        return h.report()

    def test_actual_writer_and_reader_pairs(self):
        for packed in (False,True):
            for mode in ('key_post_int4','misdirect_k'):
                with self.subTest(packed=packed,mode=mode):
                    self.setup_path(mode)
                    for n in (4,5,6):
                        r=self.step(n,packed=packed,direct=n!=5)
                        self.assertIsNone(r['first_failure'])
                    self.assertEqual((self.stores,self.reads),(3,3))
                    self.assertEqual(r['main_writes'],{'lightning_v2' if packed else 'independent':3})
                    self.assertEqual(r['gbsa'],dict(out=2,copy=1))
                    e=r['examples']['1-single']['reads'][0]
                    if mode=='key_post_int4':
                        self.assertEqual(e['reference']['key'],e['key'])
                        self.assertGreater(e['reference']['saturated'],0)
                        self.assertEqual(r['cache']['read_quantized'],2)
                    else:
                        self.assertEqual(e['destination']['source'],e['key'])
                        self.assertEqual(r['cache']['read_misdirected'],1)
                    self.h.detach()
                    self.assertFalse(self.h.previous)

    def test_measured_41_replays_same_reader_and_slot(self):
        from service_trial21 import digest
        from cache_review34 import q4_wave, q4_samples
        from fault_injection.b3.service_catalogue import describe
        import copy
        recipe=describe('b3.row41.kv_tail_corruption','q4')
        for packed in (False,True):
            self.setup_path('tail_column',256)
            report=self.step(9,packed=packed,direct=packed)
            self.assertEqual(q4_wave(report,{})['read_tail'],1)
            record=q4_samples(recipe,report['examples'])
            for key,value in [('position',1),('restored',digest(b'bad')),('key_after',None),
                              ('width',1),('zeroed',digest(b'bad')),('original_prefix',None)]:
                broken=copy.deepcopy(record)
                next(iter(broken.values()))['reads'][0][key]=value
                with self.assertRaisesRegex(ValueError,'TAIL_'):
                    q4_samples(recipe,broken)
            self.h.detach()

    def test_after_real_writer_both_paths_restore_fresh_bytes(self):
        for packed in (False,True):
            self.setup_path('tail_column')
            for n in (5,6,7):
                r=self.step(n,packed=packed,direct=packed)
                self.assertIsNone(r['first_failure'])
                k,v=self.read_snapshots[-1]
                self.assertTrue(torch.equal(k,self.kv[0]))
                self.assertFalse(torch.equal(v,self.kv[1]))
                self.assertTrue(torch.equal(self.kv[1][1,n],-k[1,n]))
                normal=self.kv[1].clone()
                normal[1,n,:,-2:]=0
                self.assertTrue(torch.equal(v,normal))
            self.assertEqual(r['cache']['read_tail'],3)
            self.assertEqual(r['cache']['restored_tail'],3)
            self.assertEqual(r['cache']['changed'],3)
            self.assertGreater(r['cache']['changed_features'],3)
            self.assertEqual(self.stores,self.reads)
            self.h.detach()
        self.setup_path('tail_column')
        r=self.step(8,bad_page=True)
        self.assertEqual(r['first_failure'],'QSA_GBSA_PAGE')
        self.assertTrue(torch.equal(self.read_snapshots[-1][1],self.kv[1]))

    def test_unknown_map_padding_and_read_never_replay(self):
        for arg,reason in ((dict(packed=True,bad_map=True),'QSA_WRITE_SOURCE'),
                           (dict(pad=130),'QSA_PADDING_WRITER'),
                           (dict(bad_page=True),'QSA_GBSA_PAGE'),
                           (dict(no_read=True),'QSA_MISSING_READER')):
            self.setup_path('key_post_int4')
            r=self.step(4,**arg)
            self.assertEqual((r['first_failure'],self.stores,self.reads),(reason,1,int('no_read' not in arg)))
            self.assertEqual(r['attempts']['hits'],0)
            self.assertEqual(r['attempts']['failed'],1)
            self.assertFalse(self.h.previous)
