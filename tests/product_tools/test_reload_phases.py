"""Rehearsal archive checks must distinguish submission and synchronization."""
import json
import unittest

from tools.service_validation.reload_phases import read_trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.before=dict(run='case',boot='worker',operation='original',rank=1,phase='before',
                         writes_by_tester=0,synchronized=True)
        self.owner=dict(path='group',order=1)
        self.events=[
            dict(event='begin',rank=1,service='case',boot='worker',operation='original',
                 diagnostic='copy-phases-v1',sources={},qualification_granted=False),
            dict(event='materialize',replay=0,buffered=1,**self.owner),
            dict(event='sync_begin',stage='materialized',prior=None),
            dict(event='sync_complete',stage='materialized'),
            dict(event='replay',replay=1,**self.owner),
            dict(event='copy',replay=1,**self.owner),
            dict(event='sync_begin',stage='before_copy',prior=3),
            dict(event='sync_complete',stage='before_copy'),
            dict(event='copy_return',slot=5),
            dict(event='sync_begin',stage='after_copy',prior=7),
            dict(event='sync_complete',stage='after_copy'),
            dict(event='layer_return',processed_inputs=True,replay=1,**self.owner),
            dict(event='closed',normal_return=True,pending=None,monitoring_released=True,prior=10,
                 counts=dict(copies_entered=1,copies_completed=1))]
    def read(self):
        return read_trace(b'\n'.join(json.dumps(dict(row,seq=i,t=i)).encode() for i,row
                          in enumerate(self.events)),self.before,{})

    def test_partial_and_wrong_slot(self):
        result=self.read()
        self.assertFalse(result['qualification_granted'])
        self.assertIsNone(result['pending_copy'])
        self.events[8]['slot']=6
        with self.assertRaisesRegex(ValueError,'TRACE_RETURN'):
            self.read()

    def test_rank_and_epoch(self):
        for key in ('boot','rank','operation','run'):
            original=self.before[key]
            self.before[key]='changed'
            with self.assertRaisesRegex(ValueError,'TRACE_IDENTITY'):
                self.read()
            self.before[key]=original

    def test_copy_return_is_not_sync(self):
        del self.events[10:12]
        self.events[-1].update(prior=7,pending=5,counts=dict(copies_entered=1,copies_completed=0))
        with self.assertRaisesRegex(ValueError,'TRACE_EMPTY_OR_PENDING'):
            self.read()
        self.events[-1]['normal_return']=False
        result=self.read()
        self.assertEqual(result['outstanding_sync'],'after_copy')
        self.assertEqual(result['pending_copy']['seq'],5)

    def test_fence_incomplete_before_routed_writeback(self):
        self.events[0]['diagnostic']='kernel-phases-v2'
        closed=self.events.pop()
        identity=dict(path='body.mlp.experts.routed_experts',order=2,cls='Routed')
        prior=10
        for phase in ('before_materialize','after_materialize','after_replay',
                      'before_quant','after_postprocess','before_restore_copy','after_restore_copy'):
            n=len(self.events)
            item=dict(event='fence_begin',prior=prior,phase=phase,
                      replay=0 if n<16 else 12,**identity)
            if phase=='before_materialize':
                item['buffered']=12
            if phase=='before_restore_copy':
                info=dict(meta=False,bytes=512)
                item.update(name='weight',kind='parameter',src=info,dst=info)
            self.events.append(item)
            if phase=='after_restore_copy':
                item['source_event']=prior
                break
            self.events.append(dict(event='fence_end',token=n))
            prior=n+1
        closed.update(normal_return=False,prior=prior)
        self.events.append(closed)
        summary=self.read()['kernel_intervals']
        self.assertEqual(summary['unfinished_sync']['phase'],'after_restore_copy')
        self.assertEqual(summary['restore_submitted_after']['name'],'weight')
        self.assertNotIn('after_restore_copy',summary['completed'])
        self.events[-2]['source_event']-=1
        with self.assertRaisesRegex(ValueError,'TRACE_RESTORE_REFERENCE'):
            self.read()
        self.events[-2]['source_event']=prior
        self.events[-1]['normal_return']=True
        with self.assertRaisesRegex(ValueError,'TRACE_KERNEL_INCOMPLETE'):
            self.read()
