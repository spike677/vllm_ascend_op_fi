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

class MultiTrace(unittest.TestCase):
    def layered(self,name,*,slab=False):
        class Many(stack.Entry):
            def configure(self,c):
                names=super().configure(c)
                stack.fixture.many(self,c)
                if slab:
                    stack.fixture.hybrid(self,c)
                return names
        io=Many()
        self.addCleanup(io.doCleanups)
        io.setUp()
        trace=Trace()
        trace.io=io
        trace.run_cycle(name)
        return trace

    def test_scheduler_groups_disjoint_and_live_readers_match(self):
        trace=self.layered(stack.fixture.cache.ALIAS_NAME,slab=True)
        report=trace.report()
        step=next(s for s in report['replica_axis']['steps'] if s['points'][0]['decode'])
        self.assertEqual(step['blocks'],{'0':[1],'1':[2]})
        for invalid,reason in (({'1':[1]},'COLLISION'),({'1':[3]},'READER'),
                               ({'2':[4]},'GROUPS'),({'1':[500]},'EXTENT')):
            with patch.dict(step['blocks'],invalid),self.assertRaisesRegex(ValueError,'STATE_SLAB_'+reason):
                trace.replay()
        self.assertTrue(trace.replay()['all_sites_read'])

    def test_missing_last_reader_on_one_engine_is_not_full_coverage(self):
        trace=self.layered(stack.fixture.cache.ALIAS_NAME)
        result=trace.replay()
        self.assertTrue(result['all_sites_read'])
        owners=trace.io.case.owners
        waves=result['waves']
        sites={str(r['rank']):dict(dispatch=dict(paths=list(r['reads']))) for r in result['layer_coverage']}
        for w in waves:
            g=w['groups'][-1]
            for i,counts in enumerate(g['reads_by_shard_and_site']):
                counts[-1]=0
                g['changed_by_shard'][i]=sum(counts)
        coverage=paired_text.layer_coverage(owners,sites,waves)
        self.assertFalse(coverage['all_sites_read'])
        self.assertEqual([d['rank'] for d in coverage['missing_site_reads']],list(owners.tp[-1]))
        with patch.dict(g,sites=g['sites'][::-1]),self.assertRaisesRegex(ValueError,'SITE_MEMBERS'):
            paired_text.layer_coverage(owners,sites,waves)

    def test_independent_recurrent_histories(self):
        trace=self.layered(stack.fixture.cache.ALIAS_NAME)
        r=trace.report()
        self.assertEqual(len(r['points']),3)
        self.assertTrue(all(p['readback']['reads'] for p in r['points']))
        changed=next(s for s in r['replica_axis']['steps']
                     if s['points'][2]['decode'] and s['points'][2]['decode'][0]['read'])
        edge=changed['points'][2]['decode'][0]
        with patch.dict(edge,physical=edge['physical']+1),self.assertRaisesRegex(ValueError,'STATE_PREDECESSOR'):
            trace.replay()
        with patch.dict(r['points'][2]['readback'],reads=0),self.assertRaisesRegex(ValueError,'STATE_TOTALS'):
            trace.replay()
        self.assertTrue(trace.replay()['triggered'])

    def test_reject_missing_or_reassigned_page_reader(self):
        trace=self.layered(stack.fixture.cache.NAMES[-1])
        r=trace.report()
        self.assertEqual(len(r['points']),3)
        with patch.dict(r,points=r['points'][1:]), self.assertRaisesRegex(ValueError,'STATE_SITE_ORDER'):
            trace.replay()
        step=r['replica_axis']['steps'][1]
        with patch.dict(step,points=step['points'][::-1]), self.assertRaisesRegex(ValueError,'STATE_STEP_SITES'):
            trace.replay()
        with patch.dict(r['points'][1]['cache'],restored_tail=0),self.assertRaisesRegex(ValueError,'STATE_TOTALS'):
            trace.replay()
        self.assertTrue(trace.replay()['triggered'])
