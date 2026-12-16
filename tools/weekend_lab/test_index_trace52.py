"""Execute the isolated subscriber against real CPU tensors and a counted op boundary."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fault_injection.b3.service_index_measure import IndexTrace, pages, read_rows
from index_review52 import validate


def prepare_indexer_indices(raw, positions, ratio, *, indices_output, lengths_output):
    valid=(raw>=0) & (raw<(positions[:,None]+1)//ratio)
    ordered=torch.where(valid,raw,2**20).sort(1).values
    indices_output.copy_(torch.where(ordered<2**20,ordered,-1))
    lengths_output[:,0]=valid.sum(1)
    return indices_output


class Boundary:
    def project_query(self, qr):
        result=self.npu.npu_quant_matmul(qr,self.wq_b.weight,self.wq_b.weight_scale,
                                         pertoken_scale=torch.ones(len(qr)))
        return result.unflatten(1,(32,128))


class Kernel:
    def _prepare_inputs_and_caches(self,attn,hidden,md,layers):
        q=hidden[:,None,:]
        projected=attn.indexer.project_query(hidden)
        return q,hidden,N(query=projected,quantized_query=projected.to(torch.int8),
                          query_scale=torch.ones(len(hidden)))

    def forward(self,attn,positions,hidden,out):
        q,_,p=self._prepare_inputs_and_caches(attn,hidden,self.md,{})
        edges=self.md.swa.query_start_loc
        lengths=(edges[1:]-edges[:-1])
        k,s=attn.indexer.k_cache.kv_cache[0]
        raw,_,_=self.ops.npu_quant_lightning_indexer_v3(
            p.quantized_query,k,hidden,p.query_scale,s.squeeze(-1),512,2,cmp_ratio=2,
            layout_q='TND',layout_k='PA_BBND',cu_seqlens_q=edges,
            seqused_k=lengths//2,cmp_residual_k=lengths%2,block_table=self.table)
        slots=attn.shared_state.topk_indices
        chosen=prepare_indexer_indices(raw.squeeze(1),self.md.positions,2,
            indices_output=slots,lengths_output=torch.zeros((len(hidden),1),dtype=torch.int32))
        y,_=self.ops.npu_sparse_flash_mla(q,cmp_kv=attn.long_kv_cache.kv_cache[0],
            cmp_block_table=self.table,cmp_ratio=2,cu_seqlens_q=edges,
            cmp_sparse_indices=chosen[:,None,:],seqused_cmp_kv=lengths//2,
            cmp_residual_kv=lengths%2)
        out.copy_(y.squeeze(1))
        return out


class IndexTraceTest(unittest.TestCase):
    def setUp(self):
        self.rootdir=TemporaryDirectory()
        self.addCleanup(self.rootdir.cleanup)
        self.root=Path(self.rootdir.name)
        self.calls=[]
        def matmul(x,w,s,pertoken_scale):
            self.calls.append('qmm')
            return torch.ones(len(x),4096)
        def select(x,*args,**kw):
            self.calls.append('qli')
            raw=torch.full((len(x),1,512),-1,dtype=torch.int32)
            raw[:,0,:2]=torch.tensor([1,0])
            return raw,None,None
        def attend(q,**kw):
            self.calls.append('mla')
            return q+1,None
        self.ops=N(npu_quant_lightning_indexer_v3=select,npu_sparse_flash_mla=attend)
        self.npu=N(npu_quant_matmul=matmul)
        self.original=matmul
        roles=N(num_hidden_layers=4,compress_ratios=[0,2,1,1],index_source_layer_ids=[1,2],
                kv_source_layer_ids=[1,2],num_attention_heads=64,index_n_heads=32,index_head_dim=128,
                candidate_source_layer_id=2,candidate_topk_blocks=2048,candidate_block_size=8,
                engram_layer_ids=[],sliding_window=128,index_topk=512)
        self.idx=idx=Boundary()
        idx.npu=self.npu
        idx.index_topk=512
        idx.packed_cache_ops=None
        idx.wq_b=N(weight=torch.ones(2,2),weight_scale=torch.ones(2))
        idx.k_cache=N(kv_cache=[(torch.ones(4,128,1,128),torch.ones(4,128,1,1))])
        self.live=m=Kernel()
        m.index_k_source_prefix='source'
        m.long_kv_source_prefix='long'
        m.role=N(is_index_source=True,is_kv_source=True,compress_ratio=2)
        m.topology=roles
        m.ops=self.ops
        m.md=N(swa=N(num_reqs=2,num_actual_tokens=8,query_start_loc=torch.tensor([0,4,8])),
               positions=torch.arange(4).repeat(2))
        m.table=torch.tensor([[1],[3]])
        self.cache=torch.ones(4,128,1,512)
        self.attn=N(v41_impl=m,indexer=idx,packed_cache_ops=None,long_kv_cache=N(kv_cache=[self.cache]),
                    shared_state=N(topk_indices=torch.empty(8,512,dtype=torch.int32)))
        model=N(named_modules=lambda **kw:[('a.layers.1.self_attn.indexer.wq_b',idx.wq_b)],
                get_submodule=lambda p:self.attn if p=='a.layers.1.self_attn' else None)
        tokens=torch.arange(8)
        self.runner=N(vllm_config=N(model_config=N(hf_text_config=roles)),model=model,
                      input_batch=N(num_reqs=2,req_ids=['one','two'],req_id_to_index={'one':0,'two':1},
                                    token_ids_cpu=tokens.numpy().reshape(2,4)),
                      query_start_loc=N(np=np.array([0,4,8])),input_ids=N(gpu=tokens))
        self.identity=dict(profile='v41-tp2-ep2',measure=True,eager=True,async_scheduling=False,
                           prefix=False,capacity=8,software={'sha256':'a'*64},rank=0,boot='test',
                           tp=[0,1],ep=[0,1])
        self.marker=dict(phase='on',variant='t',case=1,deployment='b'*64,
                         prompts=[[4,5,6,7],[0,1,2,3]])
        for ctx in (patch.dict(os.environ,DCAT_SERVICE_MEASURE='isolated'),
                    patch.dict(sys.modules,torch_npu=self.npu),
                    patch.object(torch.ops,'_C_ascend',self.ops)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def activate(self):
        tap=IndexTrace(self.runner,self.identity,self.root)
        self.addCleanup(tap.detach)
        tap.marker.write_text(json.dumps(self.marker))
        return tap

    def run_forward(self):
        out=torch.empty(8,2)
        self.assertIs(out,self.live.forward(self.attn,None,torch.ones(8,2),out))
        self.assertTrue(torch.equal(out,torch.full_like(out,2)))

    def test_actual_boundaries_reorder_and_pass_through(self):
        tap=self.activate()
        self.run_forward()
        self.assertEqual(self.calls,['qmm','qli','mla'])
        self.assertIsNone(tap.failure)
        self.assertIsNone(tap.current)
        self.assertTrue(torch.all(self.cache==1))
        records=json.loads((tap.output/'00001.json').read_bytes())
        self.assertEqual([r['choice'] for r in records],[1,0])
        self.assertEqual([r['selected_slots'] for r in records],[[[1,0],[1,1]],[[3,0],[3,1]]])
        self.assertEqual([validate(r)['visible'] for r in records],[2,2])
        tap.marker.unlink()
        self.run_forward()
        self.assertEqual(tap.reports,1)
        self.assertEqual(self.calls,['qmm','qli','mla']*2)
        tap.detach()
        self.assertIs(self.original,self.npu.npu_quant_matmul)
        self.assertNotIn('forward',vars(self.live))

    def test_invalid_pages_never_cause_retry_or_credit(self):
        tap=self.activate()
        self.live.table[0,0]=0
        self.run_forward()
        self.assertEqual(self.calls,['qmm','qli','mla'])
        self.assertEqual(tap.failure,'INDEX_PAGE')
        self.assertEqual(tap.reports,0)
        self.assertTrue((tap.output/'failed.json').is_file())

    def test_no_complete_sequence_or_distinct_requests(self):
        self.assertEqual(read_rows(self.runner,self.live.md,self.marker['prompts'][:1]),{})
        self.runner.input_batch.req_ids[0]='two'
        with self.assertRaisesRegex(ValueError,'INDEX_BATCH'):
            read_rows(self.runner,self.live.md,self.marker['prompts'])

    def test_no_observer_in_normal_service(self):
        for key,value in [('measure',False),('prefix',True),('async_scheduling',True),
                          ('profile','v41-tp8-ep8'),('capacity',1)]:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'INDEX_MEASUREMENT_ONLY'):
                IndexTrace(self.runner,dict(self.identity,**{key:value}),self.root)
        self.assertIs(self.original,self.npu.npu_quant_matmul)

    def test_bad_model_raises_once(self):
        def broken(*a,**k):
            self.calls.append('fault')
            raise RuntimeError('model error')
        self.npu.npu_quant_matmul=broken
        tap=self.activate()
        with self.assertRaisesRegex(RuntimeError,'model error'):
            self.run_forward()
        self.assertEqual(self.calls,['fault'])
        self.assertIsNone(tap.owner)
        self.assertIsNone(tap.current)
