"""An aligned TP copy must still prove its own address, slot and reader."""
import unittest
from unittest.mock import patch

import test_cache_execution as stack
from tools.service_validation import paired_text


class Trace(unittest.TestCase):
    def setUp(self):
        self.io=io=stack.Entry()
        self.addCleanup(io.doCleanups)
        io.setUp()

    def run_cycle(self,name):
        io=self.io
        args=io.variant(name)
        self.name=name
        self.public=args['public']
        self.label='dcat-'+self.public.split('.')[-1]
        return paired_text.execute_entry(io,**args,program='dcat')

    def replay(self):
        io=self.io
        return paired_text.cycle(io.doc,io.doc('startup'),io.doc('permit-scope'),self.name,
                                 self.public,'dcat',io.case.owners)

    def report(self,i=0):
        for row in self.io.doc(self.label+'-query-'+str(i))['ranks']:
            if row['value']['report']['replica_axis']['steps']:
                return row['value']['report']
        self.fail('no local steps')

    def test_previous_seed(self):
        self.run_cycle(stack.fixture.cache.ADDRESS_NAME)
        report=self.report()
        steps=report['replica_axis']['steps']
        first=next(item for step in steps for item in step['decode'] if item['changed'])
        for change in (dict(seed=first['physical']),dict(destination=first['seed']),
                       dict(request='0'*64),dict(position=128+first['position'])):
            with self.subTest(change=change), patch.dict(first,change),self.assertRaisesRegex(ValueError,'STATE_'):
                self.replay()
        with patch.dict(report,main_writes={}),self.assertRaisesRegex(ValueError,'STATE_WRITERS'):
            self.replay()
        with patch.dict(report['replica_axis'],omitted=1),self.assertRaisesRegex(ValueError,'STATE_READER'):
            self.replay()
        self.assertTrue(self.replay()['triggered'])

    def test_real_step_same_generation(self):
        self.run_cycle(stack.fixture.cache.ALIAS_NAME)
        report=self.report()
        edge=next(e for s in report['replica_axis']['steps'] for e in s['decode'] if e['read'])
        with patch.dict(edge,physical=edge['physical']+1),self.assertRaisesRegex(ValueError,'STATE_PREDECESSOR'):
            self.replay()
        with patch.dict(edge,read=False),self.assertRaisesRegex(ValueError,'STATE_HITS'):
            self.replay()
        with patch.dict(report['readback'],reads=0),self.assertRaisesRegex(ValueError,'STATE_ALIAS_READS'):
            self.replay()

    def test_tail_requires_restored_bytes(self):
        self.run_cycle(stack.fixture.cache.NAMES[-1])
        report=self.report()
        with patch.dict(report['cache'],restored_tail=0),self.assertRaisesRegex(ValueError,'STATE_TAIL'):
            self.replay()
        with patch.dict(report['replica_axis'],engine=3),self.assertRaisesRegex(ValueError,'STATE_READER'):
            self.replay()
