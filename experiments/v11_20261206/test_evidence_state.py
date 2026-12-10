import copy
import json
import tempfile
import unittest
from pathlib import Path
from tools.generate_current_evidence_state import DOCS, generate, read_sources


class EvidenceStateTests(unittest.TestCase):
    def setUp(self):
        self.index=json.loads((DOCS/'current-evidence-index.json').read_bytes())
        self.sources=read_sources(DOCS,self.index)
        # Historical count tests must not depend on a currently running window.
        if self.index.get('daily_plan_state'):
            self.sources[self.index['daily_plan_state']]['window']=None

    def test_actual_sets_and_zero_current_deployment_are_distinct(self):
        state,_=generate(self.index,self.sources)
        self.assertEqual(state['reporting_counts'], dict(functional_historical=64,
            cumulative_contract_historical=61,single_ca63_historical=61,V0_planned=61,
            V0_completed=0,current_deployment_open_names=0,total_public_names=65))
        self.assertEqual(set(state['functional']['names'])-set(state['cumulative_contract']['names']),
            {'attention.alias_write_loss','kv.misdirect.in_block','kv.misdirect.cross_block'})
        self.assertFalse(state['qualification_granted'])

    def test_executor_completed_is_not_review_pass(self):
        name='ca63-regression-r1-independent-review.json'
        self.sources[name]['status']='COMPLETED'
        state,_=generate(self.index,self.sources)
        self.assertEqual(state['reporting_counts']['single_ca63_historical'],40)

    def test_missing_restoration_not_counted_even_with_pass_status(self):
        self.sources['ca63-regression-r1-independent-review.json']['results']['norm.output_gain']['baseline_restored_equal']=False
        state,_=generate(self.index,self.sources)
        self.assertEqual(state['reporting_counts']['single_ca63_historical'],60)

    def test_mixed_candidate_is_rejected(self):
        self.sources['ca63-regression-r1-independent-review.json']['source_manifest_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'IDENTITY_MIXED'):generate(self.index,self.sources)

    def test_duplicate_name_is_rejected(self):
        self.index['names'].append(copy.deepcopy(self.index['names'][0]))
        with self.assertRaisesRegex(ValueError,'NAME_SET_MISMATCH'):generate(self.index,self.sources)

    def test_changed_evidence_rejected(self):
        self.index['sources']['n1-w02-independent-review.json']='0'*64
        with self.assertRaisesRegex(ValueError,'SHA_CHANGED'):read_sources(DOCS,self.index)

    def test_open_or_unreleased_window_never_reports_zero(self):
        self.sources[self.index['latest_window']]['state']['isolation_removed']=False
        state,_=generate(self.index,self.sources)
        self.assertIsNone(state['reporting_counts']['current_deployment_open_names'])

    def test_daily_window_supersedes_closed_historical_window(self):
        self.index['daily_plan_state']='daily-fixture'
        self.sources['daily-fixture']=dict(updated_at='2026-12-10',window=dict(status='STARTING',window_closed=False,isolation_removed=False))
        state,progress=generate(self.index,self.sources)
        self.assertIsNone(state['reporting_counts']['current_deployment_open_names'])
        self.assertIsNone(progress['current_open_names'])
        self.assertEqual(state['current_window']['status'],'STARTING')


if __name__=='__main__':unittest.main()
