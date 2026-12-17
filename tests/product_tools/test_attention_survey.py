"""Keep read-only observations distinct from kernel-launch and provider proof."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
from pathlib import Path
import tempfile
import json
import unittest

import torch

from fault_injection.b3.service_attention_snapshot import compressed, mla_record, select_rows
from fault_injection.b3.service_attention_survey import AttentionSurvey


class Observation(unittest.TestCase):
    def test_logical_boundaries(self):
        self.assertEqual(select_rows([91]),[0])
        self.assertEqual(select_rows(list(range(4096))),[90,511,513,4095])
        self.assertEqual(select_rows(list(range(1000,1010))),[9])
        with self.assertRaises(ValueError):
            select_rows([89,91])
        for length in (512,513,514,1026):
            ratio=2
            row=length-1
            used,limit,bound=compressed(list(range(512)),ratio=ratio,count=length//2,
                                        residual=length%2,rows=length,index=row)
            self.assertEqual((len(used),limit,bound),(min(length//2,512),length//2,min(length//2,512)))

    def test_order_multiplicity_and_invalid_tail(self):
        kw=dict(ratio=2,count=12,residual=1,rows=5,index=0)
        used,limit,bound=compressed([3,1,1,8,-1,-1],**kw)
        self.assertEqual((used,limit,bound),([3,1,1,8],10,6))
        for ids in ([0,-1,2],[10,0,1]):
            with self.assertRaises(ValueError):
                compressed(ids,**kw)

    def test_swa_rebased_and_cmp_absolute(self):
        q=torch.ones(1,2,4,dtype=torch.bfloat16)
        cache=torch.arange(32,dtype=q.dtype).view(2,4,1,4)
        kw=dict(ori_kv=cache,ori_sparse_indices=None,ori_topk_length=None,ori_win_left=3,
                ori_win_right=0,ori_mask_mode=4,cu_seqlens_q=torch.tensor([0,1]),
                seqused_ori_kv=torch.tensor([4]),ori_block_table=torch.tensor([[0]]),
                sinks=torch.tensor([0.,1.]),cmp_ratio=2,cmp_kv=cache,cmp_mask_mode=3,
                cmp_block_table=torch.tensor([[1]]),topk_value_mode=1,
                cmp_sparse_indices=torch.tensor([[[0,2,3,-1]]]),seqused_cmp_kv=torch.tensor([4]),
                cmp_residual_kv=torch.tensor([0]),layout_q='TND',layout_kv='PA_BBND',softmax_scale=0.5)
        before=cache.clone()
        item=mla_record(q,kw,q,0,7,replay=True)
        self.assertEqual((item['offset'],item['keys'],item['cmp_keys'],item['cmp_causal']),(4,4,3,4))
        self.assertIsNone(item['actual_partition'])
        self.assertTrue(torch.equal(cache,before))
        with self.assertRaises(ValueError):
            mla_record(q,kw,q,0,7,replay=False)
        with self.assertRaises(ValueError):
            mla_record(q,{**kw,'ori_win_left':5},q,0,7,replay=True)

    def test_v41_whole_call_swa_and_index_with_one_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            trace=AttentionSurvey.__new__(AttentionSurvey)
            q=torch.ones(1,2,4,dtype=torch.bfloat16)
            cache=torch.arange(32,dtype=q.dtype).view(2,4,1,4)
            module=NS(attn_sink=torch.tensor([0.,1.]),
                      long_kv_cache=NS(kv_cache=[cache]),
                      dsa_attn=NS(swa_cache_layer=NS(kv_cache=[cache])))
            trace.sites={id(module):'layer'}
            trace.marker=Path(directory)/'marker'
            trace.marker.touch()
            trace.output=Path(directory)/'events.jsonl'
            trace.identity=dict(rank=1,boot='a',tp=[0,1])
            trace.frame=trace.thread=trace.failed=None
            trace.calls=trace.dropped=0
            swa=NS(num_reqs=1,num_actual_tokens=1,positions=torch.tensor([3]),
                   block_table=torch.tensor([[1]]),replay_block_table=None)
            result=q.clone()*2
            op=Mock(return_value=(result,None))
            def call(layer,x,metadata,indices):
                state=metadata.swa
                replay=state.replay_block_table is not None
                table=state.replay_block_table if replay else state.block_table[:1]
                kw=dict(ori_kv=cache,ori_sparse_indices=None,ori_topk_length=None,
                        ori_win_left=3,ori_win_right=0,ori_mask_mode=4,
                        cu_seqlens_q=torch.tensor([0,1]),ori_block_table=table,
                        seqused_ori_kv=state.replay_seq_lens if replay else torch.tensor([4]),
                        sinks=layer.attn_sink,cmp_ratio=2 if replay else 0,
                        cmp_kv=cache if replay else None,cmp_mask_mode=3,
                        cmp_block_table=torch.tensor([[1]]),topk_value_mode=1,
                        cmp_sparse_indices=indices,seqused_cmp_kv=torch.tensor([4]),
                        cmp_residual_kv=torch.tensor([0]),layout_q='TND',layout_kv='PA_BBND',
                        softmax_scale=0.5)
                return trace.mla(op,x,**kw)[0]
            indices=torch.tensor([[[0,2,3,-1]]])
            self.assertIs(trace.v41(call,module,q,NS(swa=swa),None),result)
            self.assertIsNone(trace.failed)
            swa.positions=torch.tensor([7])
            swa.replay_block_table=torch.tensor([[0]])
            swa.replay_seq_lens=torch.tensor([4])
            self.assertIs(trace.v41(call,module,q,NS(swa=swa),indices),result)
            self.assertIsNone(trace.failed)
            a,b=(json.loads(s)['rows'][0] for s in trace.output.read_bytes().splitlines())
            self.assertEqual((a['path'],a['replay'],b['path'],b['replay'],b['cmp_keys']),
                             ('swa',False,'csa',True,3))
            self.assertIs(trace.v41(call,module,q,NS(swa=swa),torch.tensor([[[0,-1,2,-1]]])),result)
            self.assertEqual(trace.failed,'TRACE_CSA_HOLE')
            self.assertEqual(op.call_count,3)
            self.assertEqual(trace.calls,2)
            self.assertFalse(trace.status()['pending'])

    def test_single_call_and_no_publication_override(self):
        with tempfile.TemporaryDirectory() as directory:
            trace=AttentionSurvey.__new__(AttentionSurvey)
            module=NS()
            trace.sites={id(module):'layer'}
            trace.marker=Path(directory)/'marker'
            trace.marker.touch()
            trace.output=Path(directory)/'events.jsonl'
            trace.identity=dict(rank=1,boot='a',tp=[0,1])
            trace.frame=trace.thread=trace.failed=None
            trace.calls=trace.dropped=0
            q=torch.ones(1,2,4,dtype=torch.bfloat16)
            k=torch.ones(3,128,1,4,dtype=q.dtype)
            v=k.clone()
            out=q.clone()*4
            idx=torch.tensor([[[0,1]]])
            count=torch.tensor([[2]])
            table=torch.tensor([[1]])
            kw=dict(layout_q='TND',layout_kv='PA_BBND',mask_mode=1,residual_block_mode=1,
                    layout_sparse_pattern=4,quant_mode=0,block_table=table,
                    cu_seqlens_q=torch.tensor([0,1]),seqused_kv=torch.tensor([9]),
                    softmax_scale=0.5,out=out)
            op=Mock(return_value=(out,None))
            def dispatch(*args):
                value=trace.gbsa(op,q,k,v,idx,count,[1,4],**kw)
                return value[0]
            result=trace.qsa(dispatch,module,q,(k,v),NS(num_actual_tokens=1,block_table=table),
                             out,torch.tensor([0]),torch.tensor([8]),torch.tensor([9]))
            self.assertIs(result,out)
            self.assertIsNone(trace.failed)
            op.assert_called_once()
            record=json.loads(trace.output.read_bytes())
            self.assertEqual(record['rows'][0]['keys'],9)
            self.assertIsNone(record['rows'][0]['actual_tiling_key'])
            self.assertFalse(record['qualified'])
            self.assertFalse(trace.status()['pending'])
            # A bad page should fail observation only. Never rerun or replace the underlying call.
            table[0,0]=0
            self.assertIs(trace.qsa(dispatch,module,q,(k,v),NS(num_actual_tokens=1,block_table=table),
                             out,torch.tensor([0]),torch.tensor([8]),torch.tensor([9])),out)
            self.assertEqual(op.call_count,2)
            self.assertTrue(trace.failed)
            self.assertEqual(trace.calls,1)
