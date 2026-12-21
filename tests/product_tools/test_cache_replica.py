"""CPU fixtures for the real two-engine cache bindings and native-call boundaries."""
from copy import deepcopy
import inspect
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch import nn

from fault_injection.b3 import service_cache_replica as cache
from fault_injection.b3.service_worker import Binding
from dcatpfi_tools import service_dedicated_worker as dw
import test_text_replica as base

q,g=cache.kv,cache.gdn


def store(key,value,caches,slots):
    for i,slot in enumerate(slots.tolist()):
        if slot>=0:
            for x,pool in zip((key,value),caches):
                pool[slot//128,slot%128].copy_(x[i].view_as(pool[slot//128,slot%128]))


def packed(*,key,value,key_cache,value_cache,slot_mapping):
    store(key,value,(key_cache,value_cache),slot_mapping)


class Impl:
    def do_kv_cache_update(self,layer,key,value,caches,slots):
        store(key,value,caches,slots)

    def forward(self):
        pass

    def _dispatch_qsa(self):
        pass


class Index:
    raw_key_cache=NS(prefix='side')
    skip_topk=False
    compress_ratio=4

    def forward(self):
        pass

    def _select(self):
        pass


def gbsa(query,key,value,indices,counts,blocks,**kw):
    dst=kw.get('out',torch.empty_like(query))
    for i,n in enumerate(kw['seqused_kv'].tolist()):
        page=int(kw['block_table'][i,0])
        dst[i].copy_(key[page,:n].sum(0)+value[page,:n].sum(0))
    return dst,None


class Main(base.Owner):
    def __init__(self,width,pages):
        super().__init__(width)
        self.kv_cache=[torch.zeros(pages,128,self.num_kv_heads,256,dtype=torch.bfloat16) for _ in range(2)]
        self.impl=Impl()
        self.indexer=Index()
        self.layer_name=q.OWNER+'.attn'
        self.fuse_indexer_projection=False

    def _run_qsa(self,s):
        ctx=sys.modules[q.QSA].ctx
        slots=ctx[self.layer_name].slot_mapping
        p=s.position
        n=len(slots)
        h=self.num_kv_heads
        k=torch.arange(-128,128,dtype=torch.bfloat16).view(1,1,256).repeat(n,h,1)+p
        v=k.neg()+3
        a,b=self.kv_cache
        if s.packed:
            sys.modules[q.LI].pack_qsa_group_indices_npu(key=k,value=v,key_cache=a,value_cache=b,
                                                         slot_mapping=slots)
        else:
            self.impl.do_kv_cache_update(self,k,v,(a,b),slots)
        if s.prefill:
            return
        size=(p+1)//4
        return sys.modules[q.GBSA].generic_block_sparse_attention(k,a,b,
            torch.arange(size).view(1,1,size).repeat(h,n,1),torch.full((h,n),size),[1,4],
            block_table=ctx[self.layer_name].block_table,cu_seqlens_q=torch.arange(n+1),
            seqused_kv=torch.full((n,),p+1),layout_q='TND',layout_kv='PA_BBND',
            layout_sparse_pattern=4,mask_mode=1,residual_block_mode=1,quant_mode=0)


class Gdn(nn.Module):
    def __init__(self,width,pages):
        super().__init__()
        self.tp_size=width
        self.key_dim,self.value_dim=2,4
        self.head_k_dim=self.head_v_dim=2
        self.conv_kernel_size=4
        self.prefix=g.SITE
        self.kv_cache=[torch.ones(pages,3,8//width,dtype=torch.bfloat16),
                       torch.zeros(pages,2//width,2,2)]

    def _forward_core(self,x):
        ctx=sys.modules[g.GDN]
        if ctx.meta.num_decodes:
            return ctx.causal_conv1d_update(x,self.kv_cache[0],out=torch.empty_like(x),
                conv_state_indices=ctx.meta.non_spec_state_indices_tensor,
                query_start_loc=torch.arange(len(x)+1),null_block_id=0,max_query_len=1)
        return x


def convolution(x,state,**kwargs):
    result=kwargs['out']
    for i,slot in enumerate(kwargs['conv_state_indices']):
        result[i].copy_(state[slot].sum(0))
        state[slot,:-1].copy_(state[slot,1:].clone())
        state[slot,-1].copy_(x[i])
    return result


class Runner(base.Runner):
    __module__=base.Runner.__module__

    def __init__(self,width,engine):
        super().__init__(width,engine)
        pages=5+engine
        self.owner=Main(width,pages)
        self.model.get_submodule(q.OWNER.rsplit('.',1)[0]).self_attn=self.owner
        self.gdn=Gdn(width,pages)
        head=nn.Module()
        head.linear_attn=self.gdn
        self.model.get_submodule(g.SITE.rsplit('.',2)[0]).add_module('0',head)
        self.compilation_config=NS(static_forward_context={g.SITE:self.gdn})
        self.loaded=modules()

    def execute_model(self,s,dummy_run=False,is_profile=False):
        if dummy_run or not s.total_num_scheduled_tokens:
            return
        data=self.prepare_inputs(s)
        n=len(s.num_scheduled_tokens)
        p=s.position
        main=NS(num_actual_tokens=n,block_table=s.pages[:,None],slot_mapping=s.pages*128+p,
                qsa_request_plan=NS(covered_rows=n,requests=[NS(request_index=i,query_start=i,
                query_end=i+1,is_prefill=s.prefill) for i in range(n)]))
        meta=NS(num_actual_tokens=n,token_to_req=torch.arange(n),logical_positions=data.positions,
                seq_lens=data.positions+1)
        self.loaded[q.QSA].ctx={self.owner.layer_name:main,'side':meta}
        loc=NS(cache_indices=s.pages[:,None],query_start_loc=torch.arange(n+1))
        self.loaded[g.GDN].meta=NS(num_actual_tokens=n,num_prefills=n if s.prefill else 0,
                num_decodes=0 if s.prefill else n,num_decode_tokens=n,num_spec_decodes=0,
                non_spec_decode_metadata=NS(causal_conv1d=loc),non_spec_state_indices_tensor=s.pages)
        self.gdn._forward_core(torch.full((n,self.gdn.kv_cache[0].shape[-1]),p,dtype=torch.bfloat16))
        return self.owner._run_qsa(s)

    def prepare_inputs(self,s):
        data=super().prepare_inputs(s)
        data.positions=torch.tensor(s.positions)
        return data


def modules():
    d={key:NS(sha=val) for key,val in {**q.SOURCES,**g.SOURCES}.items()}
    d['torch_npu']=NS(get_npu_format=lambda t:2)
    d[q.LI].qsa_select_paged_tokens_lightning_v2=object()
    d[q.LI].pack_qsa_group_indices_npu=d[q.STORE].pack_qsa_group_indices_npu=packed
    d[q.GBSA].generic_block_sparse_attention=d[q.NATIVE].generic_block_sparse_attention=gbsa
    d[q.GBSA].prepare_qsa_gbsa_inputs=d[q.INPUTS].prepare_qsa_gbsa_inputs=object()
    d[q.GBSA].qsa_gbsa_attention=d[q.DISPATCH].qsa_gbsa_attention=object()
    d[q.STORE].qsa_store_cache_rows=store
    d[q.QSA]=NS(AscendQSAImpl=Impl,AscendQSAIndexer=Index,
        qsa_select_paged_tokens_lightning_v2=d[q.LI].qsa_select_paged_tokens_lightning_v2,
        qsa_store_cache_rows_fused=store,qsa_gbsa_attention=d[q.GBSA].qsa_gbsa_attention,
        get_forward_context=lambda:NS(attn_metadata=d[q.QSA].ctx))
    d[g.GDN].causal_conv1d_update=convolution
    d[g.GDN].get_forward_context=lambda:NS(attn_metadata={g.SITE:d[g.GDN].meta})
    d[g.STABLE]._loaded_path='/simulated/libfla_npu_stable.so'
    setattr(d[g.STABLE],g.UPDATE,convolution)
    return d


def frame(pos=9,ids=('s',),pages=(1,),*,start=False,packed=False):
    b=base.batch(positions=[pos]*len(ids),slot=32-len(ids))
    b.num_scheduled_tokens={k:1 for k in ids}
    b.finished_req_ids=set()
    b.scheduled_new_reqs=[NS(req_id=k) for k in ids] if start else []
    b.prefill=start
    b.position=pos
    b.pages=torch.tensor(pages)
    b.packed=packed
    return b

def install(test,c):
    os.environ['DCAT_DEDICATED_TASK']='q4-dp-cache'
    test.enterContext(patch.object(cache,'runner_signature',lambda runner,**kw:inspect.signature(runner.execute_model)))
    test.enterContext(patch.object(q,'dispatch',side_effect=base.reviewed))
    for m in (q,g):
        test.enterContext(patch.object(m,'_digest',side_effect=lambda m:m.sha))
    test.enterContext(patch.object(g,'core_identity',return_value=dict(layer=g.BASE+'.QwenGatedDeltaNetAttention',
                         patch=g.PATCH,core=g.GDN+'.AscendGatedDeltaNetAttention._forward_core')))
    test.enterContext(patch.object(g,'library',side_effect=lambda stable:
                         dict(path=stable._loaded_path,sha256=g.LAUNCHER)))
    test.enterContext(patch.object(g,'actual_entry'))
    c.runners=[Runner(len(x['tp']),x['replica']['engine']) for x in c.ids]
    c.inv=[]
    for runner,x in zip(c.runners,c.ids):
        with patch.dict(sys.modules,runner.loaded):
            c.inv.append(cache.Inventory(runner,x))
        test.assertFalse(c.inv[-1].errors)


class Cache(unittest.TestCase):
    def setUp(self):
        self.c=c=base.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        install(self,c)

    def sites(self,name):
        rows=[]
        for inv in self.c.inv:
            with patch.dict(sys.modules,inv.runner.loaded):
                rows.append(inv.discovery([name])[name])
                self.assertTrue(rows[-1]['candidate_only'],rows[-1])
        cache.verify_sites(rows,self.c.owners,self.c.ids,name)
        return rows

    def deferred(self,r):
        def library(stable):
            if stable._loaded_path is None:
                raise ValueError('ALIAS_LAUNCHER_NOT_LOADED')
            return dict(path=stable._loaded_path,sha256=g.LAUNCHER)
        self.enterContext(patch.dict(sys.modules,r.loaded))
        stable=sys.modules[g.STABLE]
        ready=stable._loaded_path
        stable._loaded_path=None
        verify=self.enterContext(patch.object(g,'library',side_effect=library))
        inv=cache.Inventory(r,self.c.ids[0])
        cold=inv.discovery(cache.NAMES)
        self.assertEqual(cold[cache.ALIAS_NAME],dict(candidate_only=False,reason='ALIAS_LAUNCHER_NOT_LOADED'))
        with self.assertRaisesRegex(ValueError,'ALIAS_LAUNCHER_NOT_LOADED'):
            inv.target(cache.ALIAS_NAME)
        stable._loaded_path=ready
        return inv,cold,verify

    def test_only_recheck_missing_launcher(self):
        inv,cold,verify=self.deferred(self.c.runners[0])
        for _ in range(3):
            live=inv.discovery(cache.NAMES)
            self.assertTrue(live[cache.ALIAS_NAME]['candidate_only'],live[cache.ALIAS_NAME])
            for name in set(cache.NAMES)-{cache.ALIAS_NAME}:
                self.assertEqual(cold[name],live[name])
        self.assertEqual(verify.call_count,2)

    def test_deferred_read_rejects_changed_pool(self):
        r=self.c.runners[0]
        inv,cold,verify=self.deferred(r)
        r.gdn.kv_cache[0]=r.gdn.kv_cache[0].clone()
        self.assertEqual(inv.discovery(cache.NAMES)[cache.ALIAS_NAME]['reason'],'CACHE_ALIAS_PIN')
        self.assertEqual(verify.call_count,1)

    def test_whole_group(self):
        self.assertEqual(dw.scope(),cache.NAMES)
        self.assertIn(cache.ADDRESS_NAME,dw.scope())
        self.assertNotIn('b3.row40.kv_misdirect.previous_seed',dw.scope())
        for name in cache.NAMES:
            rows=self.sites(name)
            broken=deepcopy(rows)
            broken[-1]['ownership']=broken[0]['ownership']
            broken[-1]['witness']=cache._proof(self.c.ids[-1],broken[-1])
            for wrong in (broken,rows[:-1],rows[::-1],rows[:2]+rows[:2]):
                with self.assertRaises(ValueError):
                    cache.verify_sites(wrong,self.c.owners,self.c.ids,name)

    def test_same_layout_replaced_pool(self):
        c=self.c
        r=c.runners[0]
        with patch.dict(sys.modules,r.loaded):
            r.owner.kv_cache[0]=r.owner.kv_cache[0].clone()
            d=c.inv[0].discovery(cache.NAMES)
            self.assertTrue(d[cache.ALIAS_NAME]['candidate_only'])
            for name in cache.NAMES:
                if name!=cache.ALIAS_NAME:
                    self.assertEqual(d[name]['reason'],'CACHE_BINDING_DRIFT')

    def test_both_writers_and_reader(self):
        c=self.c
        runner=c.runners[0]
        with patch.dict(sys.modules,runner.loaded):
            for name in cache.NAMES:
                initial=runner.gdn.kv_cache[0].clone()
                facts,module,adapter=c.inv[0].target(name)
                b=Binding(runner,module,adapter,c.inv[0],role=cache.CONTRACTS[name].role)
                b.site=facts['site']
                stamp=dict(service=c.owners.service,owner='test',generation=1,action='enable')
                b.step('drained',stamp,name)
                b.step('applied',stamp,name)
                try:
                    runner.execute_model(frame(),dummy_run=True)
                    runner.execute_model(frame(ids=(),pages=()))
                    runner.execute_model(frame(start=True))
                    for p in range(10,17):
                        runner.execute_model(frame(p,packed=p%2==0))
                    s=b.live.report()
                    self.assertIsNone(s['first_failure'],(name,s['first_failure']))
                    self.assertEqual(s['steps'],8)
                    self.assertTrue(s['attempts']['hits']>0,name)
                    rec=s['replica_axis']
                    self.assertEqual((rec['dummy'],rec['no_forward']),(1,1))
                    self.assertEqual(len(rec['steps']),8)
                    self.assertEqual(sum(edge['read'] for step in rec['steps'] for edge in step['decode']),
                                     s['attempts']['hits'])
                    self.assertEqual(dw.ready(b,runner),s)
                    if name!=cache.ALIAS_NAME:
                        self.assertEqual(s['main_writes'],{'independent':3,'lightning_v2':4})
                    if name==cache.ADDRESS_NAME:
                        self.assertEqual(rec['steps'][3]['decode'][0]['destination'],139)
                    if name==cache.ALIAS_NAME:
                        self.assertTrue(torch.equal(runner.gdn.kv_cache[0],initial))
                finally:
                    r=b.step('applied',dict(stamp,action='disable'),name)
                    self.assertTrue(r['idle_audit'])
