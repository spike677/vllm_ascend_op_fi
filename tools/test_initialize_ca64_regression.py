import copy
import unittest
from tools.initialize_ca64_regression import CA63, SHA, fresh_progress


def fixture():
    names = ['item'+str(i) for i in range(61)]
    rows = [dict(public_name=n, single_candidate_status='INDEPENDENTLY_PASSED',
        single_candidate='ca63', source_manifest_sha256=CA63, result={'status':'PASSED'},
        evidence='ca63-proof.json', raw_manifest_sha256='old-raw') for n in names]
    rows += [dict(public_name='excluded'+str(i), single_candidate_status='EXCLUDED_BY_OWNER') for i in range(4)]
    return dict(single_candidate=dict(candidate='ca63', source_manifest_sha256=CA63, passed=61, total=61), rows=rows), names


class InitializeTests(unittest.TestCase):
    def test_new_ledger_has_no_migrated_pass_or_evidence(self):
        old, names = fixture(); before = copy.deepcopy(old)
        new = fresh_progress(old, names, 'now')
        self.assertEqual(old, before)
        self.assertEqual(new['single_candidate']['passed'], 0)
        for row in new['rows'][:61]:
            self.assertEqual(row['source_manifest_sha256'], SHA)
            self.assertEqual(row['single_candidate_status'], 'PENDING')
            self.assertIsNone(row['result']); self.assertIsNone(row['evidence'])
            self.assertEqual(row['ca63_review']['result']['status'], 'PASSED')
            self.assertFalse(row['qualification_granted'])
        self.assertEqual(new['rows'][-1]['single_candidate_status'], 'EXCLUDED_BY_OWNER')

    def test_incomplete_or_mixed_candidate_cannot_initialize(self):
        old, names = fixture(); old['single_candidate']['passed'] = 60
        with self.assertRaises(AssertionError): fresh_progress(old, names, 'now')
        old, names = fixture(); old['rows'][0]['source_manifest_sha256'] = SHA
        with self.assertRaises(AssertionError): fresh_progress(old, names, 'now')

    def test_duplicate_or_missing_scope_cannot_initialize(self):
        old, names = fixture()
        with self.assertRaises(AssertionError): fresh_progress(old, names[:-1], 'now')
        with self.assertRaises(AssertionError): fresh_progress(old, names[:-1]+[names[0]], 'now')


if __name__ == '__main__':
    unittest.main()
