"""Verify the operand arriving at the reader, not merely a simulated selection."""
from collections import Counter
from types import SimpleNamespace as NS
import hashlib
import threading
import unittest

import torch

from fault_injection.b3.quant_squeeze_join import SqueezeCounters
from fault_injection.b3.service_replay import GateRead,Q4Replay,V41Replay,query_start
from fault_injection.b3.service_replay_site import validate_group
from fault_injection.b3.service_replay_step import ReplayStep


def fixture(q4=True):
    live=NS(spec=NS(mode='first_key_mass',gain=4),model='q4' if q4 else 'v41',
            first_failure=None,heads=2,dim=2,steps=10,pending=None,thread=threading.get_ident(),
            stats=SqueezeCounters(),bound=lambda:True,measure=True,examples={},trace=hashlib.sha256(),
            completed=0,padding=0,batches=Counter(),module=NS(nope_head_dim=0))
    live.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',token_row_ranges=dict(x=[0,5],y=[5,6]),
                request_ids=['x','y']),dict(x=5,y=1))
    live.path=ReplayStep(live)
    query=torch.ones(6,2,2,dtype=torch.bfloat16)
    out=torch.ones_like(query)
    return live,query,out


def published(q4=True):
    live,q,out=fixture(q4)
    path=live.path
    path.begin(q,[0,1,2,3,4,9],[[1],[2]])
    for row,n in ((4,5),(5,10)):
        kv=torch.ones(n,1,2,dtype=q.dtype)
        path.stage(row,'gbsa' if q4 else 'mla_swa',list(range(n)),[(0,1 if row==4 else 2)],
                   kv,kv,out[row],1.,sink=None if q4 else torch.full((2,),-40.))
    shadow=path.commit(out)
    return live,out,shadow


class Operand(unittest.TestCase):
    def test_real_multiply_and_projection(self):
        live,x,y=published()
        self.assertTrue(torch.equal(x[:4],y[:4]))
        self.assertFalse(torch.equal(x[4:],y[4:]))
        with GateRead(live):
            untouched=x.clone().flatten(1)*2
            value=x.flatten(1)*torch.sigmoid(torch.zeros(6,4,dtype=x.dtype))
        self.assertTrue(torch.equal(untouched,x.flatten(1)*2))
        self.assertTrue(torch.equal(value,y.flatten(1)*.5))
        self.assertIs(value,Q4Replay.project(live,lambda a:a,value))
        self.assertEqual(live.stats.counts['hits'],1)
        self.assertIsNone(live.first_failure)
        self.assertEqual(live.path.routes,{'aten::mul':1})
        self.assertEqual(live.examples['2-multi']['detail']['metrics']['changed_rows'],2)
        self.assertTrue(torch.all(x==1))

    def test_inverse_then_projection(self):
        live,x,y=published(False)
        def inverse(work,c,s,**kw):
            work.neg_()
        V41Replay.inverse(live,inverse,y.unsqueeze(1),None,None,partial_slice=[0,2],
                          negate_sin=True,rotary_mode='interleave')
        def project(attn,value):
            return value
        self.assertIs(y,V41Replay.project(live,project,live.module,y))
        self.assertEqual(live.stats.counts['hits'],1)
        self.assertIsNone(live.first_failure)
        self.assertTrue(torch.all(y<0))
        self.assertTrue(torch.all(x==1))

    def test_different_source_cannot_claim_consumption(self):
        live,x,y=published()
        with GateRead(live):
            value=x.clone().flatten(1)*torch.ones(6,4,dtype=x.dtype)
        Q4Replay.project(live,lambda a:a,value)
        self.assertEqual(live.first_failure,'MASS_PROJECT_INPUT')
        self.assertEqual(live.stats.counts['failed'],1)
        self.assertEqual(live.stats.counts['hits'],0)
        self.assertTrue(torch.all(x==1))

    def test_tampered_operand_is_rejected_before_read(self):
        live,x,y=published()
        y[4].zero_()
        with GateRead(live):
            read=x.flatten(1)*torch.sigmoid(torch.full((6,4),100.,dtype=x.dtype))
        self.assertEqual(live.first_failure,'MASS_READER_BYTES')
        self.assertTrue(torch.all(read==1))
        self.assertEqual(live.stats.counts['hits'],0)

    def test_reference_mismatch_cannot_be_called_a_replay(self):
        live,q,out=fixture()
        path=live.path
        path.begin(q,[0,1,2,3,4,0],[[1],[2]])
        kv=torch.ones(5,1,2,dtype=q.dtype)
        with self.assertRaisesRegex(ValueError,'REFERENCE_GAP'):
            path.stage(4,'gbsa',list(range(5)),[(0,1)],kv,kv,-out[4],1.)
        self.assertIsNone(live.pending)

    def test_only_one_visible_group(self):
        live,q,out=fixture()
        live.spec.gain=8
        path=live.path
        path.begin(q,[0,1,2,3,4,1],[[1],[2]])
        self.assertIs(path.commit(out),out)
        self.assertEqual(live.stats.counts['hits'],0)
        self.assertEqual(live.stats.counts['skips'],1)

    def test_equal_queries_require_actual_slice_or_output(self):
        parent=torch.zeros(8,4,2,dtype=torch.bfloat16)[:,::2]
        out=torch.empty_like(parent.contiguous())
        copy=parent[2:5].contiguous()
        self.assertEqual(query_start(parent,copy,out,out[2:5]),2)
        self.assertEqual(query_start(parent,parent[2:5],out,None),2)
        with self.assertRaisesRegex(ValueError,'NO_MAP'):
            query_start(parent,copy,out,None)
        with self.assertRaisesRegex(ValueError,'DESTINATION'):
            query_start(parent,parent[2:5],out,out[1:4])
        copy.fill_(-0.)
        with self.assertRaisesRegex(ValueError,'QUERY'):
            query_start(parent,copy,out,out[2:5])

    def test_unrelated_multiply_is_not_a_gate(self):
        live,x,y=published()
        with GateRead(live):
            value=x.flatten(1)*torch.ones(6,4,dtype=x.dtype)
        self.assertTrue(torch.all(value==1))
        self.assertEqual(live.first_failure,'MASS_GATE_SIGMOID')
        self.assertEqual(live.stats.counts['hits'],0)

    def test_qsa_mixed_union_and_decode_read_actual_masks(self):
        live,q,out=fixture()
        live.module=NS(indexer=NS(skip_topk=False))
        m=NS(num_actual_tokens=6,block_table=torch.tensor([[1],[2]]))
        caches=tuple(torch.ones(3,128,1,2,dtype=q.dtype) for _ in range(2))
        def real(layer,query,cache,meta,pub,req,pos,lens):
            for start,stop,sel,count,width,visible in [(0,5,[0,1],2,8,5),(5,6,[0,1],2,1,10)]:
                union=width==8
                segment=slice(start,stop)
                kw=dict(block_table=m.block_table[:1] if union else m.block_table[1:],
                        mask_mode=3 if union else 1,residual_block_mode=0 if union else 1,
                        layout_sparse_pattern=4,layout_q='TND',layout_kv='PA_BBND',quant_mode=0,
                        softmax_scale=live.dim**-.5,cu_seqlens_q=torch.tensor([0,stop-start]),
                        seqused_kv=torch.tensor([visible]),out=out[segment])
                if union:
                    kw['attn_mask']=torch.tensor([[[31,30,28,24,16,0,0,0]]],dtype=torch.int32)
                def op(*args,**params):
                    return params['out'],None
                Q4Replay.gbsa(live,op,q[segment],*caches,torch.tensor([[sel]]),
                              torch.tensor([[count]]),[width,4],**kw)
            return pub
        result=Q4Replay.attention(live,real,live.module,q,caches,m,out,torch.tensor([0]*5+[1]),
                                  torch.tensor([0,1,2,3,4,9]),torch.tensor([5,10]))
        self.assertIsNone(live.first_failure)
        self.assertIs(result,out)
        self.assertEqual([r['keys'] for r in live.pending['metrics']['rows']],[5,10])
        self.assertEqual(live.path.produced,{'gbsa_union':1,'gbsa':1})
        self.assertTrue(torch.all(out==1))

    def test_swa_sinks_and_joint_kv_are_read_only(self):
        live,_,_=fixture(False)
        live.dim=512
        q=torch.zeros(6,2,512,dtype=torch.bfloat16)
        cache=torch.ones(3,128,1,512,dtype=q.dtype)
        attn=NS(window_size=128,softmax_scale=512**-.5,attn_sink=torch.zeros(2),
                dsa_attn=NS(swa_cache_layer=NS(kv_cache=[cache])))
        live.module=attn
        live.impl=NS(role=NS(has_long_context=False))
        swa=NS(num_actual_tokens=6,num_reqs=2,storage_block_size=128,ori_mask_mode=4,
               ori_win_left=127,ori_win_right=0,ori_sparse_indices=None,ori_topk_length=None,
               replay_block_table=None,replay_seq_lens=None,block_table=torch.tensor([[1],[2]]),
               positions=torch.tensor([0,1,2,3,4,9]),seq_lens=torch.tensor([5,10]),
               query_start_loc=torch.tensor([0,5,6]),slot_mapping=torch.tensor([[1,i] for i in range(5)]+[[2,9]]))
        native=torch.empty_like(q)
        native[:5].fill_(5/6)
        native[5:].fill_(10/11)
        def real(attn,q,metadata,cmp):
            return V41Replay.mla(live,lambda *a,**kw:(native,None),q,
                ori_kv=cache,ori_sparse_indices=None,ori_topk_length=None,cmp_ratio=0,
                cmp_kv=None,cmp_sparse_indices=None,sinks=attn.attn_sink,softmax_scale=attn.softmax_scale,
                cu_seqlens_q=swa.query_start_loc,seqused_ori_kv=swa.seq_lens,
                ori_mask_mode=4,ori_win_left=127,ori_win_right=0,ori_block_table=swa.block_table,
                layout_q='TND',layout_kv='PA_BBND')[0]
        result=V41Replay.attention(live,real,attn,q,NS(swa=swa),None)
        self.assertIsNone(live.first_failure)
        self.assertTrue(torch.equal(native[:4],result[:4]))
        self.assertTrue(torch.all(result[4]==.5))
        self.assertTrue(torch.all(result[5]==torch.tensor(10/15,dtype=q.dtype)))
        self.assertTrue(torch.all(cache==1))

    def test_catalogue_selects_one_primitive_and_two_consumers(self):
        from fault_injection.b3.service_catalogue import MASS_NAME,describe,CONTRACTS
        from dcatpfi_tools.b3_display import location
        for model,consumer in [('q4','qsa.gate.o_proj'),('v41','mla.inverse_rotary.project')]:
            spec=describe(MASS_NAME,model,'x.self_attn')
            self.assertEqual(spec['handler'],'first_key_mass')
            self.assertEqual(spec['gain'],CONTRACTS[MASS_NAME].gain)
            self.assertEqual(spec['consumer'],consumer)
            self.assertEqual(spec['row'],28)
            self.assertEqual(spec['kind'],'transient')
            self.assertIn('注意力分母',location(spec,[]))

    def test_tp8_actual_member_order_and_shared_kv(self):
        members=[4,2,0,7,3,6,5,1]
        role=NS(key='replay',reader=lambda model:'gate')
        spec=NS(mode='first_key_mass',gain=4,role=role)
        d=dict(group=members,model='q4',heads=16,dim=256,kv_heads=2,group_size=4,consumer='gate',
               sinks=False,unsharded_tokens=True,first_eligible_row=True,sources={'ops':'ab'})
        sites=[dict(ownership=dict(q=[2*i,2*i+2],kv=[i//4,i//4+1]),method='Q4Replay',
                    site='layer.self_attn',dispatch=d,role='replay',operands=dict(heads=2,head_dim=256))
               for i in range(8)]
        validate_group(sites,members,spec)
        for bad in [sites[:-1],sites[::-1]]:
            with self.assertRaises(ValueError):
                validate_group(bad,members,spec)
        sites[5]['ownership']['kv']=[0,1]
        with self.assertRaisesRegex(ValueError,'LOCAL_KV'):
            validate_group(sites,members,spec)
