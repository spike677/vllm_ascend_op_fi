"""Short, opt-in column checks using the real sender from each CPU fixture."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_head_replica as fx
from test_head_replica import h
from tools.service_validation import paired_head


class Delivery(unittest.TestCase):
    @torch.inference_mode()
    def exercise(self,name,damage=False,padded=False):
        local=threading.local()
        gates={}
        sent={}
        def gather(processor,logits):
            rank=local.rank
            team=local.team
            self.assertEqual(team[processor.i],rank)
            self.assertNotIn(rank,sent)
            sent[rank]=logits
            gates[team].wait(timeout=15)
            result=torch.cat([sent[k] for k in team],dim=1)
            if damage and rank==case.owners.tp[0][1]:
                # Mutate peer data only, preserving the row-12 collision.
                cols=list(h.CONTRACTS[name].token_ids) if name==h.VOCAB_NAME else [0]
                result[:,cols]=64.
            return result

        t=fx.Heads()
        self.addCleanup(t.doCleanups)
        t.enterContext(patch.dict(os.environ,DCAT_HEAD_DELIVERY_SAMPLE='1'))
        t.enterContext(patch.object(fx.Processor,'_gather_logits',gather))
        t.enterContext(patch.object(torch,'npu',NS(mem_get_info=lambda:(4<<30,8<<30)),create=True))
        case=t.setup_group(padded)
        for team in case.owners.tp:
            gates[team]=threading.Barrier(len(team))
        sites={str(s['rank']):s for s in t.rows(name)}
        workers=t.bind_all(name)
        group='vllm.distributed.parallel_state'
        groups={}
        for rank,b in zip(case.rank,workers,strict=True):
            with patch.dict(sys.modules,b.runner.loaded):
                groups[rank]=b.runner.loaded[group].get_tp_group()
                b.step('applied',t.stamp,name)
        @torch.inference_mode()
        def run(i):
            local.rank=case.rank[i]
            e,local.team=next((e,team) for e,team in enumerate(case.owners.tp) if local.rank in team)
            data=fx.batch(e,slots=(2,0,4) if not e else (6,1),partial=name!=h.RANGE_NAME)
            x=torch.full((len(data.req_ids),512),1.+e,dtype=torch.bfloat16)
            try:
                workers[i].runner.sample(x,data)
            except (ValueError,RuntimeError) as exc:
                return str(exc)
        modules=dict(case.runners[0].loaded)
        modules[group]=NS(get_tp_group=lambda:groups[local.rank])
        with patch.dict(sys.modules,modules), ThreadPoolExecutor(max_workers=len(workers)) as pool:
            errs=list(pool.map(run,range(len(workers))))
        self.assertEqual(set(sent),set(case.rank))
        reports={r:deepcopy(b.snapshot()) for r,b in zip(case.rank,workers,strict=True)}
        def review(items,previous=None):
            gs=paired_head.summarize(case.owners,case.ids,name,items,previous,sites)
            return paired_head.verdict(name,[dict(groups=gs)],sites)
        try:
            if damage and name==h.NONFINITE_NAME:
                self.assertEqual([e for e in errs if e],['HEAD_SAMPLE_SENTINEL'])
                return
            self.assertFalse(any(errs),errs)
            if damage:
                with self.assertRaisesRegex(ValueError,'HEAD_PEER_DELIVERY'):
                    review(reports)
                return
            verdict=review(reports)
            self.assertTrue(verdict['both_groups_consumed'])
            self.assertEqual(verdict['sampled_peer_delivery'],'matched')
            if name==h.ORDER_NAME:
                self.assertTrue(verdict['order_demonstrated'])
            copy=deepcopy(reports)
            axis=copy[case.rank[-1]]['replica_axis']
            axis['delivery_sample']['boot']='wrong'
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_AXIS'):
                review(copy)
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_DRIFT'):
                review(copy,reports)
            del axis['delivery_sample']
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_MISSING'):
                review(copy)
            for report in copy.values():
                report['replica_axis'].pop('delivery_sample',None)
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_MISSING'):
                review(copy)
            for report in copy.values():
                del report['replica_axis']['delivery_requested']
            self.assertEqual(review(copy)['sampled_peer_delivery'],'unobserved')
        finally:
            key=workers[0].key
            proof=dict(prepared_workers=[],applied=[])
            for rank,b in zip(case.rank,workers,strict=True):
                with patch.dict(sys.modules,b.runner.loaded):
                    close=dict(t.stamp,action='disable')
                    self.assertTrue(b.step('drained',close,name)['ready'])
                    proof['prepared_workers'].append(dict(rank=rank,report=reports[rank],binding=b.key))
                    closed=b.step('applied',close,name)
                    self.assertTrue(closed['bytes_verified'] and b.audit()['idle_audit'])
                    proof['applied'].append(dict(closed,rank=rank))
            paired_head.check_recovery(reports,proof,sites,key)
            stale=(*key[:2],key[2]+1,key[3])
            for r in proof['prepared_workers']:
                r['binding']=stale
            with self.assertRaisesRegex(ValueError,'HEAD_PEER_GENERATION'):
                paired_head.check_recovery(reports,proof,sites,stale)
            self.assertTrue(t.doCleanups())

    def test_dual_entries_with_real_peer_sends(self):
        import test_head_execution as entry
        module='vllm.distributed.parallel_state'
        local=threading.local()
        def gather(processor,logits):
            local.sent[processor.i]=logits
            local.gate.wait(timeout=15)
            return torch.cat(local.sent,dim=1)

        class Trial(entry.TestHeadExecution):
            def configure(self,c):
                self.enterContext(patch.dict(os.environ,DCAT_HEAD_DELIVERY_SAMPLE='1'))
                self.enterContext(patch.object(fx.Processor,'_gather_logits',gather))
                self.pool=self.enterContext(ThreadPoolExecutor(max_workers=2))
                return super().configure(c)

            def drive(self,i,key,data):
                e=self.answers%len(self.case.owners.tp)
                team=self.case.owners.tp[e]
                runners=[self.case.runners[list(self.case.rank).index(k)] for k in team]
                tps=[r.loaded[module].get_tp_group() for r in runners]
                modules=dict(runners[0].loaded)
                modules[module]=NS(get_tp_group=lambda:local.tp)
                @torch.inference_mode()
                def invoke(index):
                    local.tp=tps[index]
                    local.sent=sent
                    local.gate=gate
                    b=fx.batch(e,slots=(31,),sequence=key)
                    if step:
                        b.num_computed_prefill_tokens_np=[3]
                        b.num_scheduled_tokens=[1]
                        b.query_start_loc_np=[0,1]
                        b.logits_indices=torch.tensor([0])
                        b.positions=torch.tensor([2+step])
                    return runners[index].sample(torch.ones(1,512,dtype=torch.bfloat16),b)
                with patch.dict(sys.modules,modules):
                    for step in range(data['max_tokens']):
                        sent=[None]*len(team)
                        gate=threading.Barrier(len(team))
                        list(self.pool.map(invoke,range(len(team))))
                return 3

        c=Trial()
        self.addCleanup(c.doCleanups)
        c.setUp()
        for name in c.names:
            for program in ('dcat','dcatpfi-registry'):
                with self.subTest(name=name,entry=program):
                    result=entry.paired_text.execute_entry(c,**c.variant(name),program=program)
                    self.assertTrue(result['both_groups_consumed'] and result['state_restored'])
                    self.assertEqual(result['sampled_peer_delivery'],'matched')
                    self.assertFalse(result['qualification_granted'] or c.paused or c.blocked)

    def test_two_groups(self):
        for name in h.NAMES:
            for damage in (False,True):
                with self.subTest(name=name,damage=damage):
                    self.exercise(name,damage)

    def test_trim_padded_tail(self):
        self.exercise(h.VOCAB_NAME,padded=True)
