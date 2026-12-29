"""Public reduction contract, actual bindings and per-rank ownership on CPU."""
from copy import deepcopy
from dataclasses import replace
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from fault_injection.b3 import service_catalogue as registry
from fault_injection.b3.service_worker import Binding
from fault_injection.b3.service_reduction import Q4Reduction, V41Reduction
from fault_injection.b3.service_reduction_site import SITE,local_partition,validate_group

NAME=registry.ORDER_NAME
SPEC=registry.CONTRACTS[NAME]


class Method:
    def apply(self,layer,x,bias=None):
        return torch.nn.functional.linear(x,layer.weight,bias)


class Projection:
    def __init__(self,n,i):
        self.n,self.i=n,i

    def _gather_logits(self,local):
        pieces=[torch.zeros_like(local) for _ in range(self.n)]
        pieces[self.i]=local
        return torch.cat(pieces,dim=1)

    def _get_logits_normal(self,hidden_states,lm_head,embedding_bias=None):
        local=lm_head.quant_method.apply(lm_head,hidden_states,bias=embedding_bias)
        return self._gather_logits(local)


class Runner:
    def __init__(self,members,member):
        self.batch_sharder=None
        self.input_batch=NS(num_reqs=2,req_ids=['A','B'],logits_indices=torch.tensor([0,2]),
                num_draft_tokens=0,query_start_loc_np=[0,1,3],positions=torch.tensor([0,2,3]),
                num_computed_prefill_tokens_np=[0,2],prefill_len_np=[1,6],num_scheduled_tokens=[1,2])
        self.num_discarded_requests=1
        self.discard_request_indices=NS(np=[1])
        n=len(members)
        total=n*8
        lo=8*member
        bounds=NS(org_vocab_start_index=lo,org_vocab_end_index=lo+8,
                  added_vocab_start_index=total,added_vocab_end_index=total,
                  padded_org_vocab_start_index=lo,padded_org_vocab_end_index=lo+8,
                  padded_added_vocab_start_index=total,padded_added_vocab_end_index=total)
        w=torch.zeros(8,512,dtype=torch.bfloat16)
        w[:,::16]=torch.tensor([256,1,-256,1]+[0]*28,dtype=w.dtype)
        self.head=NS(tp_rank=member,tp_size=n,quant_method=Method(),weight=w,shard_indices=bounds,
                     org_vocab_size=total,org_vocab_size_padded=total,
                     num_embeddings=total,num_embeddings_padded=total)
        self.processor=Projection(n,member)
        modules={SITE:self.head,'language_model.logits_processor':self.processor}
        self.model=NS(get_submodule=modules.__getitem__)

    def sample(self,hidden_states,input_batch):
        return self.processor._get_logits_normal(hidden_states,self.head)


class ReductionLifecycle(unittest.TestCase):
    def test_topology(self):
        for ids in ((0,1),(11,5,4,3,9,13,8,7)):
            sites=[]
            for member in range(len(ids)):
                head=Runner(ids,member).head
                part=local_partition(head,ids,member)
                sites.append(dict(role=SPEC.role.key,ownership=dict(partition=part),
                    operands=Q4Reduction.operands(head),dispatch=dict(group=list(ids),groups=32,
                    hidden=512,gather='all_gather',mode='STANDARD',storage_format=2,
                    consumer='logits_processor._gather_logits')))
            validate_group(sites,ids,SPEC)
            for case in ('gap','missing','reorder','shard','dtype','consumer','format','stride'):
                altered=deepcopy(sites)
                if case=='gap': altered[0]['ownership']['partition']['shard']['org_vocab_end_index']-=1
                if case=='missing': altered.pop()
                if case=='reorder': altered.reverse()
                if case=='consumer':
                    for site in altered: site['dispatch']['consumer']='wrong_reader'
                if case=='format':
                    for site in altered: site['dispatch']['storage_format']=29
                if case=='stride': altered[-1]['operands']['weight']['stride']=[1,512]
                if case=='shard': altered[-1]['operands']['weight']['shape'][1]=2048
                if case=='dtype': altered[-1]['operands']['weight']['dtype']='torch.int8'
                with self.subTest(case=case),self.assertRaises((RuntimeError,ValueError)):
                    validate_group(altered,ids,SPEC)

    def test_per_call_and_undo(self):
        stamp=dict(service='isolated',owner='cpu',generation=1)
        for adapter in (Q4Reduction,V41Reduction):
            for member in (0,1):
                members=[5,1]
                group=NS(rank_in_group=member,ranks=members)
                with patch.dict(sys.modules,{'vllm.distributed.parallel_state':NS(get_tp_group=lambda:group)}):
                    runner=Runner(members,member)
                    head=runner.head
                    before=head.weight.clone()
                    x=torch.ones(2,512,dtype=torch.bfloat16)
                    base=runner.sample(x,runner.input_batch)
                    binding=Binding(runner,head,adapter,None,measure=True,role=SPEC.role)
                    for phase in ('drained','applied'):
                        binding.step(phase,dict(stamp,action='enable'),NAME)
                    for i in range(2):
                        result=runner.sample(x,runner.input_batch)
                        self.assertTrue(torch.equal(result[1],base[1]))
                    report=binding.snapshot()
                    self.assertEqual(report['attempts']['consumed'],2)
                    self.assertEqual(report['reduction']['order_deltas'],16)
                    self.assertEqual(report['reduction']['joined'],2)
                    self.assertEqual(report['persistent_writes'],0)
                    self.assertEqual(report['examples']['1']['read']['valid'],[0])
                    for phase in ('drained','applied'):
                        end=binding.step(phase,dict(stamp,action='disable'),NAME)
                    self.assertTrue(end['idle_audit'] and torch.equal(head.weight,before))
                    self.assertTrue(torch.equal(runner.sample(x,runner.input_batch),base))
                    self.assertNotIn('_gather_logits',vars(runner.processor))

    def test_order_contract(self):
        for n in (True,-1,7,65,4.0):
            with self.assertRaises(ValueError):
                replace(SPEC,gain=n)
