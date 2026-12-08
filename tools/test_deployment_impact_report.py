import copy
import json
import tempfile
import unittest
from pathlib import Path
from tools.deployment_impact_report import FIELDS, compare, read_json, select


def catalog():
    def contract(cid, dimensions, dependencies=()):
        return dict(id=cid, depends_on=dimensions, dependency_ids=list(dependencies),
                    depends_on_evidence={d: ['reviewed-function'] for d in dimensions})
    return dict(contracts=[contract('C01', ['runtime_source']),
                           contract('C20', ['native_abi']),
                           contract('C16', ['model_structure'], ['C20'])],
                recipes=[dict(public_name='module', required_contract_ids=['C01']),
                         dict(public_name='kv', required_contract_ids=['C16'])],
                foundation=dict(mandatory_contract_ids=[]))


def identity():
    result = dict(image_digest='image', source_manifest_sha256='candidate',
                  model_artifact_manifest_sha256='model')
    for paths in FIELDS.values():
        for path in paths:
            target = result
            keys = path.split('.')
            for key in keys[:-1]:
                target = target.setdefault(key, {})
            target[keys[-1]] = 'observed-' + path
    return result


class ImpactReportTests(unittest.TestCase):
    def test_identical_facts_never_grant_admission(self):
        result = compare(identity(), identity(), catalog())
        self.assertEqual(result['affected_public_names'], {})
        self.assertIsNone(result['admission_decision'])
        self.assertIsNone(result['compatibility_decision'])
        self.assertIsNone(result['recovery_decision'])
        self.assertFalse(result['qualification_granted'])

    def test_two_missing_fields_are_not_equal(self):
        result = compare({}, {}, catalog())
        self.assertEqual(set(result['affected_public_names']), {'module', 'kv'})
        self.assertTrue(all(r['status'] == 'INSUFFICIENT_EVIDENCE' for r in result['dimensions'].values()))

    def test_changed_runtime_targets_only_documented_contract(self):
        a, b = identity(), identity(); b['software']['vllm'] = 'new'
        result = compare(a, b, catalog())
        self.assertEqual(result['affected_public_names'], {'module': ['C01']})

    def test_dependency_change_propagates_to_kv(self):
        a, b = identity(), identity(); b['native_library_manifest_sha256'] = 'new'
        result = compare(a, b, catalog())
        self.assertEqual(result['affected_public_names'], {'kv': ['C16']})
        self.assertEqual(result['contracts']['C16']['dependency_impacts'], ['C20'])

    def test_unknown_versions_remain_unknown(self):
        a = identity(); a['software']['vllm'] = 'UNKNOWN'
        result = compare(a, a, catalog())
        self.assertEqual(result['dimensions']['runtime_source']['status'], 'INSUFFICIENT_EVIDENCE')

    def test_changed_with_missing_schema_is_not_complete_comparison(self):
        a, b = identity(), identity(); b['software']['torch-npu'] = 'new'
        b.pop('operator_schema_manifest_sha256')
        result = compare(a, b, catalog())
        self.assertEqual(result['dimensions']['torch_npu_schema']['status'], 'CHANGED_WITH_GAPS')

    def test_unreviewed_dimension_refused(self):
        c = catalog(); c['contracts'][0]['depends_on'].append('A3_compatible')
        with self.assertRaisesRegex(ValueError, 'REVIEWED_DEPENDENCY_LABELS_REQUIRED'):
            compare(identity(), identity(), c)

    def test_missing_basis_refused(self):
        c = catalog(); c['contracts'][0]['depends_on_evidence'] = {}
        with self.assertRaisesRegex(ValueError, 'REVIEWED_DEPENDENCY_LABELS_REQUIRED'):
            compare(identity(), identity(), c)

    def test_required_foundation_changes_affect_all_names(self):
        c = catalog(); c['foundation']['mandatory_contract_ids'] = ['C01']
        a, b = identity(), identity(); b['runtime_source_manifest_sha256'] = 'new'
        result = compare(a, b, c)
        self.assertEqual(set(result['affected_public_names']), {'module', 'kv'})

    def test_inputs_unmodified_and_no_raw_identity_values_in_report(self):
        a = identity(); before = copy.deepcopy(a)
        result = compare(a, a, catalog())
        self.assertEqual(a, before)
        self.assertNotIn('observed-software.vllm', json.dumps(result))

    def test_conditional_branch_is_reported_without_mandatory_binding(self):
        c = catalog(); c['recipes'][0]['branch_contracts'] = [{'contract_ids': ['C20']}]
        a, b = identity(), identity(); b['native_library_manifest_sha256'] = 'new'
        result = compare(a, b, c)
        self.assertNotIn('module', result['affected_public_names'])
        self.assertEqual(result['conditional_public_names'], {'module': ['C20']})

    def test_duplicate_json_keys_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'input.json'; p.write_text('{"a":1,"a":2}')
            with self.assertRaisesRegex(ValueError, 'DUPLICATE_JSON_KEY'):
                read_json(p)

    def test_json_pointer_selects_exact_rank_no_implicit_first_rank(self):
        data = {'ranks': [{'environment': {'rank': 7}}, {'environment': {'rank': 9}}]}
        self.assertEqual(select(data, '/ranks/1/environment'), {'rank': 9})
        with self.assertRaises(KeyError):
            select(data, '/environment')


if __name__ == '__main__':
    unittest.main()
