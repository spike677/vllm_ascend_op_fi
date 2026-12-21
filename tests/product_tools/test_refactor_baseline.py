"""Regression checks for the offline inventory, not runtime qualification."""
from copy import deepcopy
import unittest

from tools.service_validation import refactor_baseline as baseline


class OfflineInventory(unittest.TestCase):
    def test_imports_are_candidates_even_in_local_scopes(self):
        sources = {'demo/source.py': b"VALUES = {'" + b'4' * 64 + b"': None}\n",
                   'demo/relative.py': b"def choose():\n    from .source import VALUES\n",
                   'demo/alias.py': b"from . import source as paths\n",
                   'demo/lazy.py': b"if False:\n    import demo.source\n"}
        report = baseline.source_index(sources)
        owner = report['files']['demo/source.py']
        self.assertEqual(owner['importers'], ['demo.alias', 'demo.lazy', 'demo.relative'])
        self.assertEqual(owner['definitions'], [dict(lines=[1], symbol='VALUES', usage='key')])
        self.assertNotIn('approved', owner)

    def test_comments_do_not_introduce_checks(self):
        sha = b'a' * 64
        body = b"# '" + sha + b"'\nreturn_value='" + sha + b"'\nif ref=='" + sha + b"': pass\n"
        report = baseline.source_index({'mod.py': body})
        self.assertEqual(report['occurrences'], 2)
        self.assertEqual({d['usage'] for d in report['files']['mod.py']['definitions']},
                         {'comparison', 'value'})

    def test_module_collision(self):
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_MODULE'):
            baseline.source_index({'a.py': b'', 'a/__init__.py': b''})

    def test_duplicate_or_missing_rows(self):
        ledger = {'rows': [dict(row=i) for i in range(1, 42)]}
        self.assertEqual(len(baseline.unique_rows(ledger)), 41)
        for invalid in [True, 2, '1', 42]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'LEDGER_ROWS'):
                ledger['rows'][0]['row'] = invalid
                baseline.unique_rows(ledger)

    def setUp(self):
        self.row = dict(task='ordinary', public='quant.saturation', internal='row9', alias='demo',
                        rows=[9], semantic={'consumer_role': 'quantized_product'},
                        operation={'gain': 1/256}, projection={'boundaries': ['qkv', 'qsa_index']},
                        target_filter={'module_glob': '*.self_attn.*'}, recovery='ONLINE_CHECK_REQUIRED',
                        dcat={'enable': ['inject']}, registry={'enable': ['enable']})

    def serialize(self, row):
        task = row['task']
        return baseline.canonical(baseline.contract_key(task, row, {'DCAT_DEDICATED_TASK': task}))

    def test_same_public_name_does_not_merge_experts(self):
        other = dict(self.row, task='experts')
        self.assertNotEqual(self.serialize(self.row), self.serialize(other))
        with self.assertRaisesRegex(ValueError, 'TASK_SCOPE'):
            baseline.contract_key('ordinary', self.row, {'DCAT_DEDICATED_TASK': 'experts'})

    def test_old_success_cannot_hide_contract_delta(self):
        for key, change in [('semantic', {'consumer_role': 'other'}),
                            ('recovery', 'RESTART_REQUIRED'), ('operation', {'gain': 2/256}),
                            ('target_filter', {}), ('projection', {'boundaries': ['qkv']}),
                            ('dcat', {'enable': []}), ('registry', {'enable': []})]:
            with self.subTest(key=key):
                other = deepcopy(self.row)
                other.update({key: change}, blue=[{'successful': True}])
                self.assertNotEqual(self.serialize(self.row), self.serialize(other))

    def test_evidence_and_implementation_are_separate_from_contract(self):
        other = dict(self.row, blue=[{'successful': False}], candidate_functions={'method': 'new'})
        self.assertEqual(self.serialize(self.row), self.serialize(other))


if __name__ == '__main__':
    unittest.main()
