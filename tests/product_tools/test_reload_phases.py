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
