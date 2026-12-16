from contextlib import contextmanager
from copy import deepcopy
import dataclasses
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.service_catalogue import CONTRACTS, VOCAB, VOCAB_NAME, describe
from fault_injection.b3.service_worker import Binding
from fault_injection.b3.service_vocabulary import Q4Vocabulary, V41Vocabulary
from fault_injection.b3.service_vocabulary_site import SITE, describe_local
from fault_injection.b3.service_vocabulary_group import validate_group
import test_vocabulary_ops74


SPEC=CONTRACTS[VOCAB_NAME]


class Method:
    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(x,layer.weight,bias)


class Processor:
    def __init__(self, head, others, member):
        self.head,self.others,self.member=head,others,member

    def _gather_logits(self, local):
        pieces=[torch.zeros_like(local) for _ in range(self.others+1)]
        pieces[self.member]=local
        return torch.cat(pieces,dim=1)

    def _get_logits_normal(self, hidden_states, lm_head, embedding_bias=None):
        local=lm_head.quant_method.apply(lm_head,hidden_states,bias=embedding_bias)
        return self._gather_logits(local)[:,:lm_head.org_vocab_size]


class Runner:
    def __init__(self,head,members,member):
        self.logits=Processor(head,len(members)-1,member)
        self.model=NS(get_submodule={SITE:head,'language_model.logits_processor':self.logits}.__getitem__)
        self.input_batch=NS(num_reqs=2,req_ids=['A','B'],logits_indices=torch.arange(2),
                            num_computed_prefill_tokens_np=[4,2],prefill_len_np=[4,5],
                            num_scheduled_tokens=[1,3])
        self.batch_sharder=None
        self.num_discarded_requests=0
        self.discard_request_indices=NS(np=[])

    def sample(self,hidden_states,input_batch):
        return self.logits._get_logits_normal(hidden_states,self.logits.head)


@contextmanager
def local_tp(members,local):
    group=NS(ranks=members,rank_in_group=local)
    mod=NS(get_tp_group=lambda:group)
    with patch.dict(sys.modules,{'vllm.distributed.parallel_state':mod}):
        yield group


def layout(members):
    heads,_=test_vocabulary_ops74.Ownership().table(members)
    sites=[]
    for i,rank in enumerate(members):
        head=heads[rank]
        head.quant_method=Method()
        part,plan=describe_local(head,members,i,SPEC.token_ids)
        sites.append(dict(role=VOCAB.key,ownership=dict(partition=part,local_rows=plan['local'][str(rank)]),
                          dispatch=dict(group=list(members),tokens=list(SPEC.token_ids),owner=plan['owner']),
                          operands=Q4Vocabulary.operands(head)))
    return heads,sites


def stamp(action):
    return dict(service='development',owner='this',generation=1,action=action)


class VocabularyService(unittest.TestCase):
    def test_catalogue(self):
        data=describe(VOCAB_NAME,'q4',SITE)
        self.assertEqual(data['mode'],data['handler'])
        self.assertEqual(data['gain'],SPEC.gain)
        self.assertEqual(data['token_ids'],list(SPEC.token_ids))
        self.assertTrue(SPEC.persistent)
        for params in (dict(gain=1),dict(gain=257),dict(token_ids=(10,12)),dict(snapshot_cap_bytes=1<<21)):
            with self.assertRaises(ValueError):
                dataclasses.replace(SPEC,**params)

    def test_all_members(self):
        members=(3,6,10,7,1,11,20,5)
        heads,sites=layout(members)
        plan=validate_group(sites,members,SPEC)
        self.assertEqual(plan['owner'],3)
        for key in ('missing','swapped','duplicate','local','owner','seal'):
            mutated=deepcopy(sites)
            if key=='missing': mutated.pop()
            if key=='swapped': mutated[1],mutated[2]=mutated[2],mutated[1]
            if key=='duplicate': mutated[2]=mutated[1]
            if key=='local': mutated[1]['ownership']['local_rows']=[0]
            if key=='owner': mutated[0]['dispatch']['owner']=1
            if key=='seal': mutated[0]['operands']['weight']['sha256']=None
            with self.subTest(key=key),self.assertRaises((RuntimeError,ValueError)):
                validate_group(mutated,members,SPEC)

    def test_install_two_reads_and_cleanup(self):
        members=(11,8)
        heads,sites=layout(members)
        validate_group(sites,members,SPEC)
        for adapter in (Q4Vocabulary,V41Vocabulary):
            for i,rank in enumerate(members):
                head=heads[rank]
                before=head.weight.clone()
                with local_tp(members,i):
                    runner=Runner(head,members,i)
                    binding=Binding(runner,head,adapter,None,measure=True,role=VOCAB)
                    for stage in ('drained','applied'):
                        binding.step(stage,stamp('enable'),VOCAB_NAME)
                    self.assertEqual(torch.equal(before,head.weight),i!=0)
                    for scale in (1,2):
                        x=torch.ones((2,8),dtype=torch.bfloat16)*scale
                        res=runner.sample(x,runner.input_batch)
                        self.assertEqual(res.shape,(2,29))
                    report=binding.snapshot()
                    self.assertEqual(report['attempts']['consumed'],2)
                    self.assertEqual(report['attempts']['hits'],0 if i else 2)
                    self.assertEqual(report['persistent_writes'],int(not i))
                    self.assertEqual(report['vocabulary']['output_rows'],4)
                    self.assertTrue(binding.matches())
                    binding.step('drained',stamp('disable'),VOCAB_NAME)
                    closed=binding.step('applied',stamp('disable'),VOCAB_NAME)
                    self.assertTrue(closed['idle_audit'] and torch.equal(before,head.weight))
                    self.assertEqual(len(closed['final']['physical_recovery']),int(not i))
                    self.assertNotIn('apply',vars(head.quant_method))

    def test_postwrite_failure_undo(self):
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        members=(3,9)
        heads,_=layout(members)
        head=heads[3]
        saved=head.weight.clone()
        with local_tp(members,0):
            runner=Runner(head,members,0)
            live=Binding(runner,head,Q4Vocabulary,None,role=VOCAB)
            live.step('drained',stamp('enable'),VOCAB_NAME)
            with patch.object(VocabularyPatch,'verify',side_effect=ValueError('POSTWRITE')):
                with self.assertRaisesRegex(ValueError,'POSTWRITE'):
                    live.step('applied',stamp('enable'),VOCAB_NAME)
            self.assertFalse(torch.equal(saved,head.weight))
            with self.assertRaisesRegex(ValueError,'OWNER'):
                live.step('rolled_back',dict(stamp('enable'),owner='different'),VOCAB_NAME)
            result=live.step('rolled_back',stamp('enable'),VOCAB_NAME)
            self.assertTrue(result['idle_audit'] and torch.equal(saved,head.weight))
            self.assertNotIn('_gather_logits',vars(runner.logits))

class Resolution(unittest.IsolatedAsyncioTestCase):
    async def test_controller_rejects_inconsistent_metadata(self):
        from dcatpfi_tools.service_control import Controller
        from unittest.mock import AsyncMock
        members=(3,6,10,7,1,11,20,5)
        _,sites=layout(members)
        for site in sites:
            site.update(witness='a'*64,permit='f'*64,site=SITE,method='Q4Vocabulary')
        rows=[dict(rank=r,ok=True,boot=str(r),sites={VOCAB_NAME:s}) for r,s in zip(members,sites)]
        invoke=AsyncMock(return_value=list(reversed(rows)))
        ctl=Controller(NS(collective_rpc=invoke,vllm_config=NS(parallel_config=NS(tensor_parallel_size=8))))
        ctl.members=members
        ctl.boots={str(r):str(r) for r in members}
        found=(await ctl.resolve([VOCAB_NAME]))[VOCAB_NAME]
        self.assertEqual(found['site'],SITE)
        sites[3]['ownership']['local_rows']=[10]
        miss=(await ctl.resolve([VOCAB_NAME]))[VOCAB_NAME]
        self.assertNotIn('site',miss)
        self.assertIn('VOCAB_ADMISSION',miss['reason'])
        self.assertIsNone(ctl.current)
