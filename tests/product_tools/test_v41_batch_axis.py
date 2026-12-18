"""Tests for the explicit V1 batch profile and independent evidence review."""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_dedicated_single import trial_capacity
from dcatpfi_tools.service_dedicated_worker import scope
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_nonfinite_shared import REPLAY, REPLAY_SHA
from fault_injection.b3.service_v41_rows import BatchAxis, SOURCES
from fault_injection.b3.service_v41_prebound import BATCHED, NAMES
from tools.service_validation.v41_batch_review import batch_axis
from test_v41_prebound import configured
from test_v41_production import Run


def record(axis):
    frame=({'request_ids':('a','b')},{'b':3,'a':200})
    axis.record(frame,[Span('a',0,128),Span('b',128,131)],
                dict(early=dict(members=2,physical=203,valid=203,changed=2),
                     late=dict(members=2,physical=131,valid=131,changed=1)))
    axis.record(({'request_ids':('b','a')},{'a':1,'b':1}),None,
                {k:dict(members=2,physical=2,valid=2,changed=0) for k in ('early','late')})


class BatchEvidence(unittest.TestCase):
    def test_authorized_capacity_is_not_the_observed_batch(self):
        with patch.dict(os.environ,dict(DCAT_DEDICATED_TASK='v41-batched-queries',
                                       DCAT_DEDICATED_DP='isolated-v41-1x2')):
            self.assertEqual(scope(),BATCHED)
            self.assertEqual(trial_capacity(False),8)
            with self.assertRaises(ValueError):
                trial_capacity(True)
            trial=configured(0,8)
            site=trial.inv.discovery([BATCHED[0]],{'0':'boot0','1':'boot1'})[BATCHED[0]]
            self.assertEqual(site['dispatch']['batch_axis'],'v1_request_suffix.1')
            with self.assertRaisesRegex(ValueError,'V41_LOCAL_PROFILE'):
                type(trial.inv)(trial.runner,trial.identity,trial.cache,trial.ops,names=NAMES,links=trial.links)
            os.environ['DCAT_DEDICATED_TASK']='v41-queries'
            self.assertEqual(trial_capacity(False),1)
            self.assertEqual(scope(),NAMES)

    def test_replay_matches_each_request_and_every_physical_read(self):
        axis=BatchAxis()
        record(axis)
        dispatch=dict(batch_axis='v1_request_suffix.1',
                      replay=dict(start=1,window=128,sources={**SOURCES,REPLAY:REPLAY_SHA}),
                      readers=[dict(weight='early',layer_idx=0),dict(weight='late',layer_idx=1)])
        rows=dict(early=205,late=133)
        reads=dict(early=2,late=2)
        report=dict(batch_axis=axis.evidence(),physical_reads=reads,multi_reads=reads,
                    valid_rows=rows,physical_rows=rows,producer_members={'2':4},
                    changed_rows=dict(early=2,late=1),multi_changed_rows=dict(early=2,late=1),
                    query_axis=dict(counts=dict(full_rows=207,full_reads=3,compacted_steps=1,
                                                compacted_reads=1,compacted_rows=131,excluded_rows=72),
                                    sample=dict(layer=1,scheduled=203,retained=131,
                                                suffixes=[[200,0,128],[3,128,131]])))
        api=[dict(response=dict(usage=dict(prompt_tokens=x,completion_tokens=2))) for x in (200,3)]
        def check(r,old=()):
            return batch_axis(r,dispatch,api,dict(forwards=4,rows=205,compacted=1,excluded=72),list(old),True)
        actual,a=check(report)
        self.assertEqual((actual['forwards'],actual['compacted'],a['members']),(2,1,{'2':2}))
        self.assertTrue(all(len(k)==64 for s in axis.steps for k in s['keys']))
        for reason,mutate in (
                ('BATCH_RETAINED',lambda s:s[0].update(retained=[129,2])),
                ('BATCH_ORDER',lambda s:s[0].update(keys=s[0]['keys'][:1]*2)),
                ('BATCH_READERS',lambda s:s[1]['reads'].pop('late')),
                ('BATCH_READ_RANGE',lambda s:s[0]['reads'].update(late=[132,1])),
                ('BATCH_REQUESTS',lambda s:s[1]['keys'].__setitem__(1,'f'*64)),
                ('BATCH_TOTALS',lambda s:s[0]['reads'].update(early=[203,3]))):
            bad=deepcopy(report)
            mutate(bad['batch_axis']['steps'])
            with self.assertRaisesRegex(ValueError,reason):
                check(bad)
        with self.assertRaisesRegex(ValueError,'BATCH_ORDER'):
            check(report,axis.steps[:1])
        with self.assertRaisesRegex(ValueError,'BATCH_HISTORY'):
            check(report,[{}])
        for _ in range(32):
            record(axis)
        self.assertEqual(len(axis.steps),64)
        self.assertTrue(axis.truncated)
        report['batch_axis']=axis.evidence()
        with self.assertRaisesRegex(ValueError,'BATCH_HISTORY'):
            check(report)

    def test_record_bound_to_actual_qmm_consumption(self):
        sim=Run()
        sim.hooks.batch_axis=BatchAxis()
        sim.hooks.attach()
        try:
            sim.run()
            first=sim.hooks.report()['batch_axis']
            sim.use_cv=False
            sim.run()
        finally:
            sim.hooks.detach()
        report=sim.hooks.report()
        self.assertEqual(len(first['steps']),1)
        steps=report['batch_axis']['steps']
        self.assertEqual(len(steps),2)
        for s in steps:
            self.assertEqual(s['scheduled'],[2,1])
            self.assertEqual(s['retained'],[2,1])
            self.assertEqual(set(s['reads']),set(report['physical_reads']))
            self.assertTrue(all(x==3 and y>0 for x,y in s['reads'].values()))
        self.assertEqual(sum(len(s['reads']) for s in steps),len(sim.received))

    def test_shared_cursor_counts_physical_reuse_and_unequal_suffixes(self):
        from tools.service_validation.v41_batch_review import shared_axis
        dispatch=dict(batch_axis='v1_shared_suffix.1',
                      replay=dict(start=1,window=128,sources={**SOURCES,REPLAY:REPLAY_SHA}),
                      geometry={'layers':[0,1]},affected=['gate'],
                      readers=[dict(gate='a',down='b'),dict(gate='c',down='d')])
        axis=BatchAxis()
        calls=[[0,0,'direct',203,2,{'gate':3},[3,2]],[1,0,'replay_cursor',131,2,{'gate':2},[1,2]]]
        axis.capture((dict(request_ids=['x','y']),{'x':200,'y':3}),
                     [Span('x',0,128),Span('y',128,131)],calls)
        first={f'{i}/{j}/{route}':dict(logical=i,physical=j,mapping=route,valid=n,adjacent=p,
                                      changed=d,shared_counts=parts)
               for i,j,route,n,p,d,parts in calls}
        report=dict(batch_axis=axis.evidence(),shared_calls={k:1 for k in first},
                    shared_rows={k:v['valid'] for k,v in first.items()},first_shared=first,
                    changed_rows={'a':5},events={'changed_reads':2},
                    axis=dict(counts=dict(full_rows=203,full_reads=1,compacted_steps=1,
                                          compacted_reads=1,compacted_rows=131,excluded_rows=72),
                              sample=dict(layer=1,scheduled=203,retained=131,
                                          suffixes=[[200,0,128],[3,128,131]])))
        api=[dict(response=dict(usage=dict(prompt_tokens=x,completion_tokens=1))) for x in (200,3)]
        def check(r):
            return shared_axis(r,dispatch,api,dict(forwards=2,rows=203,compacted=1,excluded=72),
                               [],'shared_int8')
        actual,summary,effect=check(report)
        self.assertEqual((actual['forwards'],summary['members'],effect['both_fields_changed']),(1,{'2':1},2))
        for key,value,reason in ((1,1,'MAP'),(3,128,'MAP'),(4,1,'MAP'),(6,[3,2],'FIELDS')):
            bad=deepcopy(report)
            bad['batch_axis']['steps'][0]['reads'][1][key]=value
            with self.assertRaisesRegex(ValueError,'SHARED_BATCH_'+reason):
                check(bad)
        bad=deepcopy(report)
        bad['changed_rows']={'a':3,'c':2}
        with self.assertRaisesRegex(ValueError,'SHARED_BATCH_COUNTS'):
            check(bad)

    def test_extra_rows_and_wrong_suffix_owner_rejected(self):
        axis=BatchAxis()
        frame=({'request_ids':('x',)},{'x':200})
        with self.assertRaisesRegex(ValueError,'BATCH_SUFFIX_OWNER'):
            axis.record(frame,[Span('y',0,128)],{'test':dict(members=1,valid=128,physical=128,changed=0)})
        with self.assertRaisesRegex(ValueError,'BATCH_READER_CLOSURE'):
            axis.record(frame,None,{'test':dict(members=1,valid=200,changed=0,physical=201)})
        self.assertEqual(axis.steps,[])
