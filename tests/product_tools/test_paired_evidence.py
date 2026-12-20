"""Check cross-artifact drift with internally valid counts and fresh outer hashes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from tools.service_release import paired_evidence as audit


class CrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Pin the earlier blue record set. This suite neither needs access to
        # raw device archives nor grants a deployment based on the summaries.
        root=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
        names=('build-dev179','paired-provenance-dev179a','paired-client-dev179c',
               'paired-client-delta-dev179','paired-upgrade-dev179','paired-binding-dev179',
               'mechanisms-dev179','paired-prior-dev179a','paired-impact-dev179a','variant-trace-dev169')
        cls.files={}
        cls.data={}
        for key,name in zip(audit.INPUTS,names,strict=True):
            f=root/(name+'.json')
            raw=f.read_bytes()
            cls.files[key]=(f,sha256(raw).hexdigest())
            cls.data[key]=json.loads(raw)

    def test_whole_review_without_upgrading_history(self):
        r=audit.reconcile(self.files)
        self.assertFalse(r['qualification_granted'] or r['actual_84'] or r['field_elf_proven'])
        summary=r['summary']
        self.assertEqual(summary['endpoint_cycles'],{'dcat':50,'dcatpfi-registry':50})
        self.assertEqual(summary['unrecorded_fields'],{'primitive_id':11})
        self.assertEqual((summary['same_install'],summary['historical_only'],summary['missing']),(20,22,2))
        bad=dict(self.files,client=(self.files['client'][0],'0'*64))
        with self.assertRaisesRegex(ValueError,'INPUT_SHA'):
            audit.reconcile(bad)

    def test_same_name_does_not_share_recovery_or_selectors(self):
        task='q4-dp-scales'
        resident='q4-ep-resident-scales'
        name='weight.scale_corruption'
        variants=self.data['delta']['tasks']
        for field,reason in [('recovery','RECOVERY_SCOPE'),('command_sha256','SCOPE_OR_COMMAND')]:
            with self.subTest(field=field):
                replay=deepcopy(variants[task])
                replay['cases'][name][field]=variants[resident]['cases'][name][field]
                rows,=[x['commands'] for x in self.data['binding']['exports'] if x['task']==task]
                with self.assertRaisesRegex(ValueError,reason):
                    audit._cases(task,rows,audit._keyed(self.data['impact']['commands']),
                                 self.data['client']['windows']['profiles'][task],replay)

    def test_no_fallback_from_second_stack(self):
        for mutator,expected in (
            (lambda c:c['checks']['q3']['native']['config']['ingress']['cli'].reverse(),'NATIVE_REFERENCE'),
            (lambda c:c['checks']['q3']['checks']['profiles'].pop('q4-dp-attention'),'PROFILE_SET'),
            (lambda c:c['checks']['q3']['native'].update(api_count=True),'NATIVE_REFERENCE'),
            (lambda c:c['checks']['q3']['checks'].update(software='0'*64),'STATIC_IDENTITY')):
            c=deepcopy(self.data['client'])
            mutator(c)
            with self.assertRaisesRegex(ValueError,expected):
                audit._tasks(self.data['binding'],self.data['impact'],c,self.data['delta'],self.data['upgrade'])

    def test_wrong_gain_type_and_query_drift(self):
        prior=deepcopy(self.data['prior'])
        impact=deepcopy(self.data['impact'])
        inst=self.data['client']['windows']['installed']
        row,=[c for c in prior['runs']['qprod153-review.json']['combinations'] if c['recipe_row']==2]
        self.assertEqual(row['observed']['gain'],96)
        row['observed']['gain']=96.0
        with self.assertRaisesRegex(ValueError,'RUN_SEMANTICS'):
            audit._archive_refs(prior,impact,inst)
        row['observed']['gain']=96
        ref=next(r for cmd in impact['commands'] for r in cmd['receipts'] if r['original_join'])
        ref['observed']['endpoints']['dcat']['queries']+=1
        with self.assertRaisesRegex(ValueError,'ORIGINAL_COUNTS'):
            audit._archive_refs(prior,impact,inst)

    def test_duplicate_preserves_count(self):
        rows=self.data['impact']['commands']
        with self.assertRaisesRegex(ValueError,'REPEATED_COMBINATION'):
            audit._keyed([*rows[:-1],rows[0]])
