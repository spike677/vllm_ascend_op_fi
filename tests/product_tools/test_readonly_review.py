import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/overnight_20261203'))
from review_survey import review


class ReadonlyProofReview(unittest.TestCase):
    def setUp(self):
        target = dict(root='model', module_path='norm', attribute='forward')
        expected = dict(module='model', qualname='RMSNorm.forward', signature='(self, x)', source_sha256='a' * 64)
        self.document = dict(records=[dict(l3=dict(mechanism='18.api_half'))], native_sha256={},
                             technical_review={'18.api_half': dict(targets=[dict(target, expected=expected)], native_roles=[])})
        item = dict(mechanism='18.api_half', status='DIRECTLY_APPLICABLE', reasons=[], qualification_granted=False,
                    technical=dict(applicable=True, observations=[dict(target=target, observed=expected, differences=[])]))
        self.rows = [dict(rank=rank, items=[copy.deepcopy(item)], native={}, authority_installed=False,
                          permits_installed=False, injection_performed=False, model_tensors_read=False) for rank in (0, 1)]

    def test_complete_proof_is_only_technical_applicability(self):
        result = review(self.rows, self.document)
        self.assertTrue(result['all_directly_applicable'])
        self.assertFalse(result['qualification_granted'])

    def test_missing_callable_cannot_keep_applicable_label(self):
        self.rows[1]['items'][0]['technical']['observations'] = []
        with self.assertRaisesRegex(ValueError, 'CALLABLE_PROOF_INCOMPLETE'):
            review(self.rows, self.document)

    def test_changed_source_rejected_even_if_difference_list_is_empty(self):
        self.rows[0]['items'][0]['technical']['observations'][0]['observed']['source_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'CALLABLE_PROOF_CHANGED'):
            review(self.rows, self.document)

    def test_rank_local_gap_is_recorded_without_inventing_applicability(self):
        item = self.rows[1]['items'][0]
        item.update(status='NEEDS_ADAPTATION', reasons=['TARGET_MODULE_MISSING'])
        item['technical'] = dict(applicable=False, observations=[])
        result = review(self.rows, self.document)
        self.assertEqual(result['rank_decision_mismatches'], ['18.api_half'])
        self.assertFalse(result['all_directly_applicable'])


if __name__ == '__main__':
    unittest.main()
