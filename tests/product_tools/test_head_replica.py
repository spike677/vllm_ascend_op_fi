"""CPU counterexamples using real Worker selectors and two independently ordered TP groups."""
from copy import deepcopy
import inspect
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
import numpy as np

from fault_injection.b3 import service_head_replica as h
from fault_injection.b3.service_worker import Binding
from test_service_replicas import group
import test_text_replica as text


class UnquantizedEmbeddingMethod:
    def apply(self,layer,x,bias=None):
        return torch.nn.functional.linear(x,layer.weight,bias)


STANDARD=NS(name='STANDARD')


class Head(nn.Module):
    def __init__(self,member,padded=False):
        super().__init__()
        self.tp_rank=member
        self.tp_size=2
        self.parallel_mode=STANDARD
        self.bias=None
        self.quant_method=UnquantizedEmbeddingMethod()
        self.org_vocab_size_padded=self.num_embeddings_padded=32
        n=self.org_vocab_size=self.num_embeddings=31 if padded else 32
        start=member*16
        self.shard_indices=NS(org_vocab_start_index=start,org_vocab_end_index=min(start+16,n),
            added_vocab_start_index=n,added_vocab_end_index=n,
            padded_org_vocab_start_index=start,padded_org_vocab_end_index=start+16,
            padded_added_vocab_start_index=n,padded_added_vocab_end_index=n)
        w=torch.randn(16,512,generator=torch.Generator().manual_seed(873+member),dtype=torch.bfloat16)
        self.weight=nn.Parameter(w,requires_grad=False)


class Processor(nn.Module):
    use_all_gather=True
    logits_as_input=False
    scale=1.0
    soft_cap=None
    head_dtype=None
    def __init__(self,member,padded=False):
        super().__init__()
        self.i=member
        self.org_vocab_size=31 if padded else 32
        self.calls=0

    def _get_logits_normal(self,hidden_states,lm_head,embedding_bias=None):
        local=self._apply_head(lm_head,hidden_states,embedding_bias)
        return self._gather_logits(local)[:,:self.org_vocab_size]

    def _get_logits(self,hidden_states,lm_head,embedding_bias=None):
        return self._get_logits_normal(hidden_states,lm_head,embedding_bias)

    def _apply_head(self,lm_head,hidden_states,embedding_bias):
        return lm_head.quant_method.apply(lm_head,hidden_states,bias=embedding_bias)

    def _gather_logits(self,logits):
        local=logits
        self.calls+=1
        # CPU stand-in for one completed gather. Supply a peer shard selected
        # by the harness. Never infer a real collective from this test.
        other=torch.zeros_like(local)
        if getattr(self,'sentinel',False):
            other[:,0]=float('inf')
        return torch.cat((local,other) if self.i==0 else (other,local),dim=-1)


class Sampler:
    def sample(self,logits,expanded_idx_mapping,idx_mapping,idx_mapping_np,pos):
        return logits.argmax(1)


class Runner(text.Runner):
    __module__=text.Runner.__module__
    def __init__(self,tp,dp,padded=False):
        super().__init__(len(tp.ranks),dp)
        self.vllm_config.model_config.hf_text_config.hidden_size=512
        self.head=Head(tp.rank_in_group,padded)
        self.processor=Processor(tp.rank_in_group,padded)
        self.model.language_model.lm_head=self.head
        self.model.language_model.logits_processor=self.processor
        self.model_state=NS(compute_sample_logits=self.compute)
        self.sampler=Sampler()
        v=h.vocabulary
        modules=self.loaded={k:NS(sha=d[0]) for k,d in v.SOURCES.items()}
        modules['vllm_ascend.worker.v2.model_runner']=NS(lmhead_tp_enable=lambda:False)
        modules['vllm.distributed.parallel_state']=NS(get_tp_group=lambda:tp)
        modules['torch_npu']=NS(get_npu_format=lambda weight:2)
        modules['vllm_ascend.ops.vocab_parallel_embedding'].__dict__.update(
            AscendLogitsProcessor=Processor,AscendParallelLMHead=Head,VocabParallelMode=NS(STANDARD=STANDARD))
        op=lambda:None
        utils=modules[v.LAYERS+'utils']
        utils.default_unquantized_gemm=op
        utils.dispatch_unquantized_gemm=lambda:op
        modules[v.LAYERS+'vocab_parallel_embedding'].__dict__.update(
            UnquantizedEmbeddingMethod=UnquantizedEmbeddingMethod,
            dispatch_unquantized_gemm=utils.dispatch_unquantized_gemm)

    def compute(self,x):
        return self.processor._get_logits(x,self.head)

    def sample(self,hidden_states,input_batch):
        b=input_batch
        logits=self.compute(hidden_states)
        if getattr(self,'copy',False):
            logits=logits.clone()
        return self.sampler.sample(logits,b.expanded_idx_mapping,b.idx_mapping,b.idx_mapping_np,
                                   b.positions[b.logits_indices])


def batch(engine=0,partial=False,slots=(31,7),sequence='seq'):
    n=len(slots)
    return NS(num_reqs=n,num_draft_tokens=0,req_ids=[f'{sequence}-{engine}-{k}' for k in slots],
        logits_indices=torch.arange(n)*3+2,positions=torch.arange(3).repeat(n),
        query_start_loc_np=np.arange(n+1)*3,
        idx_mapping_np=np.array(slots),idx_mapping=torch.tensor(slots),expanded_idx_mapping=torch.tensor(slots),
        num_computed_prefill_tokens_np=[0]*n,prefill_len_np=[3+int(partial and k==0) for k in range(n)],
        num_scheduled_tokens=[3]*n)


class Heads(unittest.TestCase):
    def setup_group(self,padded=False):
        c=self.c=text.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-head'))
        self.enterContext(patch.object(h,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
        self.enterContext(patch('fault_injection.b3.service_qsa_input._digest',lambda m:m.sha))
        c.runners=[]
        c.inv=[]
        for x in c.ids:
            tp=group(x['tp'],x['rank'])
            r=Runner(tp,x['replica']['engine'],padded)
            x['runtime']=h.deployment(r)
            c.runners.append(r)
            with patch.dict(sys.modules,r.loaded):
                c.inv.append(h.Inventory(r,x))
                if not padded:
                    self.assertFalse(c.inv[-1].errors)
        self.stamp=dict(service=c.owners.service,owner='dcat-'+'a'*32,generation=1,action='enable')
        return c

    def rows(self,name):
        c=self.c
        records=[]
        for i,r in zip(c.inv,c.runners):
            with patch.dict(sys.modules,r.loaded):
                records.append(i.discovery([name])[name])
                self.assertTrue(records[-1]['candidate_only'],records[-1])
        h.verify_sites(records,c.owners,c.ids,name)
        return records

    def test_last_rows_exclude_padding_and_reject_same_request_twice(self):
        b=batch(partial=True)
        b.query_start_loc_np=np.array([0,3,6,8])
        b.positions=torch.cat((b.positions,torch.tensor([0,0])))
        self.assertEqual(h.sample_rows(b)[1],(1,))
        for indices in ([1,0],[2,2],[2,6],[5,2]):
            b.logits_indices=torch.tensor(indices)
            with self.assertRaisesRegex(ValueError,'VOCAB_REQUEST_ENDS'):
                h.sample_rows(b)
        b.logits_indices=torch.tensor([2,5])
        b.query_start_loc_np[1]=2
        with self.assertRaisesRegex(ValueError,'VOCAB_REQUEST_ENDS'):
            h.sample_rows(b)

    def test_changed_source_is_not_a_gather_or_a_refusal(self):
        c=self.setup_group()
        runner=c.runners[-1]
        key=h.vocabulary.LAYERS+'utils'
        with patch.dict(sys.modules,runner.loaded):
            runner.loaded[key].sha='a'*64
            c.inv[-1]=h.Inventory(runner,c.ids[-1])
            for name in h.NAMES:
                rows=self.rows(name)
                self.assertIn(key,rows[-1]['upstream']['unverified'])
                self.assertNotIn(key,rows[0]['upstream'].get('unverified',()))
                self.assertNotIn('sources',rows[-1]['dispatch'])
            with patch.object(Processor,'_apply_head',lambda self,hidden_states,lm_head,embedding_bias:None):
                invalid=h.Inventory(runner,c.ids[-1])
                self.assertEqual(set(invalid.errors),set(h.NAMES))
                self.assertFalse(invalid.records)

    def test_teams(self):
        c=self.setup_group()
        for n in h.NAMES:
            rows=self.rows(n)
            for broken in (rows[::-1],rows[:-1],rows[:3]+rows[:1]):
                with self.assertRaises(ValueError):
                    h.verify_sites(broken,c.owners,c.ids,n)
            for field,value in [('group',list(c.owners.world)),('group',list(c.owners.tp[0])),
                                ('group',list(reversed(c.owners.tp[1]))),('mode','REPLICATED')]:
                bad=deepcopy(rows)
                rec=bad[2]
                rec['dispatch'][field]=value
                rec['witness']=h._proof(c.ids[2],rec)
                with self.assertRaises(ValueError):
                    h.verify_sites(bad,c.owners,c.ids,n)

    def test_padded_vocab(self):
        c=self.setup_group(True)
        self.rows(h.VOCAB_NAME)
        for inv in c.inv:
            self.assertEqual(set(inv.errors),set(h.NAMES)-{h.VOCAB_NAME})

    def bind_all(self,name):
        c=self.c
        self.rows(name)
        result=[]
        for i,r in zip(c.inv,c.runners):
            with patch.dict(sys.modules,r.loaded):
                rec,target,adapter=i.target(name)
                b=Binding(r,target,adapter,i,role=h.CONTRACTS[name].role)
                b.site=rec['site']
                self.assertTrue(b.step('drained',self.stamp,name)['ready'])
                self.assertIsNone(b.live)
                result.append(b)
        return result

    def test_partial_owner_commit_failure_restores_both_groups(self):
        c=self.setup_group()
        name=h.VOCAB_NAME
        before=[r.head.weight.clone() for r in c.runners]
        bindings=self.bind_all(name)
        for x,b in zip(before,bindings):
            self.assertTrue(torch.equal(x,b.target.weight))
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        real=VocabularyPatch.install
        def fail_after_write(o):
            real(o)
            if o.module is c.runners[2].head:
                raise ValueError('TEST_SECOND_OWNER_FAILED')
        with patch.object(VocabularyPatch,'install',fail_after_write):
            with self.assertRaisesRegex(ValueError,'TEST_SECOND_OWNER_FAILED'):
                for b,r in zip(bindings,c.runners):
                    with patch.dict(sys.modules,r.loaded):
                        b.step('applied',self.stamp,name)
        for i,(r,b,x) in enumerate(zip(c.runners,bindings,before)):
            self.assertEqual(torch.equal(x,r.head.weight),i%2==1)
            with patch.dict(sys.modules,r.loaded):
                receipt=b.step('rolled_back',self.stamp,name)
                self.assertTrue(receipt['idle_audit'])
                self.assertTrue(torch.equal(x,r.head.weight))
                self.assertIsNone(b.live)
                self.assertFalse(any('_d032_v2' in vars(f) for f in
                    (r.sample,r.processor._get_logits_normal,r.sampler.sample)))

    @torch.inference_mode()
    def test_declared_head_plan_handoff_preserves_both_tp_groups(self):
        from fault_injection.b3.service_text_plan import TextSession
        c=self.setup_group()
        os.environ.pop('DCAT_DEDICATED_TASK')
        for i,(r,inv) in enumerate(zip(c.runners,c.inv,strict=True)):
            before=r.head.weight.clone()
            prior=None
            with patch.dict(sys.modules,r.loaded),patch.object(torch,'npu',
                    NS(mem_get_info=lambda *a:(4<<30,8<<30)),create=True):
                for generation,name in enumerate((*h.NAMES,h.ORDER_NAME),1):
                    facts,head,cls=inv.target(name)
                    b=Binding(r,head,cls,inv,role=h.CONTRACTS[name].role)
                    b.site=facts['site']
                    tx=TextSession.select(name,b)
                    self.assertEqual(tx.plan.policy.method,
                                     'restore_vocab_block' if name==h.VOCAB_NAME else 'release_private')
                    if prior:
                        prior.transfer_idle(tx,generation)
                    r.processor.sentinel=name==h.NONFINITE_NAME
                    r.processor.calls=0
                    stamp=dict(self.stamp,generation=generation)
                    tx.worker_step('drained',stamp,name,operation='on')
                    self.assertTrue(torch.equal(r.head.weight,before))
                    self.assertIsNone(b.live)
                    tx.worker_step('applied',stamp,name,operation='on')
                    self.assertEqual(set(inv.writers[name]),{(id(o),k) for o,k,*_ in b.live.pins})
                    self.assertEqual(not torch.equal(r.head.weight,before),name==h.VOCAB_NAME and i%2==0)
                    r.sample(torch.ones(2,512,dtype=torch.bfloat16),batch(i//2,slots=(31,3)))
                    status=tx.worker_status()
                    self.assertIsNone(status['first_failure'])
                    self.assertEqual(status['readers'],2)
                    self.assertEqual(status['replica_axis']['sampled'],1)
                    off=dict(stamp,action='disable')
                    tx.worker_step('drained',off,name,operation='off')
                    tx.worker_step('applied',off,name,operation='off')
                    self.assertTrue(tx.audit()['bytes_verified'])
                    self.assertTrue(torch.equal(r.head.weight,before))
                    prior=tx

    def test_each_gather_reads_and_cleanup(self):
        c=self.setup_group()
        for name in (h.VOCAB_NAME,h.ORDER_NAME,h.NONFINITE_NAME):
            with self.subTest(name=name):
                for i,(b,r) in enumerate(zip(self.bind_all(name),c.runners)):
                    r.processor.sentinel=name==h.NONFINITE_NAME
                    r.processor.calls=0
                    x=r.head.weight.clone()
                    with patch.dict(sys.modules,r.loaded):
                        b.step('applied',self.stamp,name)
                        for slot in (31,12):
                            inp=batch(i//2,partial=True,slots=(slot,3))
                            r.sample(torch.ones(2,512,dtype=torch.bfloat16),inp)
                        report=b.snapshot()
                        self.assertEqual(r.processor.calls,2)
                        self.assertEqual(report['readers'],2)
                        self.assertEqual(report['replica_axis']['sampled'],2)
                        self.assertEqual(report['replica_axis']['steps'][0]['selected'],[1])
                        self.assertEqual(report['persistent_writes'],int(i%2==0 and name==h.VOCAB_NAME))
                        disable=dict(self.stamp,action='disable')
                        b.step('drained',disable,name)
                        closed=b.step('applied',disable,name)
                        self.assertTrue(closed['bytes_verified'])
                        self.assertTrue(torch.equal(x,r.head.weight))
                        self.assertEqual(closed['operands'],b.before)

    def test_consumption_by_engine_with_idle_replica(self):
        from tools.service_validation.paired_head import summarize
        c=self.setup_group()
        for name in (h.ORDER_NAME,h.VOCAB_NAME,h.NONFINITE_NAME):
            sites={str(z['rank']):z for z in self.rows(name)}
            bindings=self.bind_all(name)
            for b,r in zip(bindings,c.runners):
                r.processor.sentinel=name==h.NONFINITE_NAME
                with patch.dict(sys.modules,r.loaded):
                    b.step('applied',self.stamp,name)
            previous=None
            for wave in range(2):
                records={}
                for i,(b,r) in enumerate(zip(bindings,c.runners)):
                    with patch.dict(sys.modules,r.loaded):
                        if i//2==wave:
                            r.sample(torch.ones(2,512,dtype=torch.bfloat16),batch(wave,True))
                        records[c.rank[i]]=b.snapshot()
                def replay(data):
                    return summarize(c.owners,c.ids,name,data,previous,sites)
                out=replay(records)
                self.assertEqual(out[wave]['scheduled'],[3,3])
                self.assertEqual(out[wave]['reads_by_shard'],[1,1])
                self.assertFalse(out[1-wave]['changed_and_read'])
                for field,value in [('engine',1-wave),('omitted',1)]:
                    bad=deepcopy(records)
                    bad[c.rank[wave*2]]['replica_axis'][field]=value
                    with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                        replay(bad)
                bad=deepcopy(records)
                bad[c.rank[wave*2]]['replica_axis']['steps'][0]['requests'].reverse()
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    replay(bad)
                if wave:
                    bad=deepcopy(records)
                    for i in (2,3):
                        bad[c.rank[i]]['replica_axis']['steps'][0]['requests']=records[c.rank[0]]['replica_axis']['steps'][0]['requests']
                    with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                        replay(bad)
                previous=records
            for b,r in zip(bindings,c.runners):
                with patch.dict(sys.modules,r.loaded):
                    b.step('applied',dict(self.stamp,action='disable'),name)

    def test_wrong_prefill_rows_rollback_before_consumer(self):
        c=self.setup_group()
        r=c.runners[0]
        for name in h.NAMES:
            with self.subTest(name=name):
                b=self.bind_all(name)[0]
                data=batch(partial=True)
                data.logits_indices=torch.tensor([1,0])
                with patch.dict(sys.modules,r.loaded):
                    before=r.head.weight.clone()
                    b.step('applied',self.stamp,name)
                    try:
                        with self.assertRaisesRegex(ValueError,'VOCAB_REQUEST_ENDS'):
                            r.sample(torch.ones(2,512,dtype=torch.bfloat16),data)
                        self.assertIsNotNone(b.snapshot()['first_failure'])
                    finally:
                        b.step('rolled_back',self.stamp,name)
                    self.assertTrue(b.audit()['restored'])
                    self.assertTrue(torch.equal(before,r.head.weight))

    def test_sampler_copy_is_not_proof(self):
        c=self.setup_group()
        b=self.bind_all(h.ORDER_NAME)[0]
        r=c.runners[0]
        with patch.dict(sys.modules,r.loaded):
            b.step('applied',self.stamp,h.ORDER_NAME)
            r.copy=True
            with self.assertRaisesRegex(ValueError,'HEAD_SAMPLE_READER'):
                r.sample(torch.ones(2,512,dtype=torch.bfloat16),batch())
            self.assertIsNotNone(b.snapshot()['first_failure'])
            b.step('rolled_back',self.stamp,h.ORDER_NAME)
            self.assertTrue(b.audit()['restored'])

    def test_unaccounted_write_fails_before_next_enable(self):
        c=self.setup_group()
        r=c.runners[0]
        r.head.weight[0].add_(1)
        with patch.dict(sys.modules,r.loaded):
            for name in h.NAMES:
                with self.assertRaisesRegex(ValueError,'HEAD_REPLICA_DRIFT'):
                    c.inv[0].target(name)

    def test_block_non_owner_drift_and_stale_tp(self):
        c=self.setup_group()
        r=c.runners[1]
        with patch.dict(sys.modules,r.loaded):
            tp=r.loaded['vllm.distributed.parallel_state'].get_tp_group()
            with patch.object(tp,'ranks',list(reversed(tp.ranks))):
                with self.assertRaisesRegex(ValueError,'HEAD_REPLICA_PATH'):
                    c.inv[1].target(h.VOCAB_NAME)
            with patch.object(r.loaded['vllm_ascend.worker.v2.model_runner'],'lmhead_tp_enable',return_value=True):
                with self.assertRaisesRegex(ValueError,'HEAD_REPLICA_PATH'):
                    c.inv[1].target(h.ORDER_NAME)
            r.batch_sharder=object()
            with self.assertRaisesRegex(ValueError,'HEAD_REPLICA_PATH'):
                c.inv[1].target(h.RANGE_NAME)

    @torch.inference_mode()
    def test_mixed_range_step_keeps_full_invocation_clean(self):
        c=self.setup_group()
        b=self.bind_all(h.RANGE_NAME)[0]
        r=c.runners[0]
        x=torch.ones(2,512,dtype=torch.bfloat16)
        with patch.dict(sys.modules,r.loaded):
            expected=r.sample(x,batch(partial=True))
            b.step('applied',self.stamp,h.RANGE_NAME)
            actual=r.sample(x,batch(partial=True))
            self.assertTrue(torch.equal(expected,actual))
            report=b.snapshot()
            self.assertEqual(report['cancellation']['partial_skips'],1)
            self.assertEqual(report['cancellation']['operand_reads'],0)
            self.assertEqual(report['attempts']['hits'],0)
            b.step('applied',dict(self.stamp,action='disable'),h.RANGE_NAME)
