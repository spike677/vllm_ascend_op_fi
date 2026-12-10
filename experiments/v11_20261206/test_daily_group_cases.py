import copy
import unittest
from tools.daily_group_cases import names, check_counts, check_physical_restoration


class DailyGroupsTests(unittest.TestCase):
    def query(self):
        return dict(ranks=[dict(rank=r, ok=True, value=dict(failure=None,
            targets=[dict(applied=1, consumed=16, failed=0)])) for r in (0, 1)])

    def test_weight_write_and_repeated_consumption_are_distinct(self):
        query = self.query()
        check_counts('weights', 'weight.zero', query, [])
        with self.assertRaisesRegex(AssertionError, 'COUNT_MISMATCH'):
            check_counts('logits', 'logits.random', query, [])

    def test_zero_write_requires_exact_nonowner_guard(self):
        query = self.query(); value = query['ranks'][1]['value']; value['targets'][0]['applied'] = 0
        with self.assertRaisesRegex(AssertionError, 'NONOWNER_UNPROVEN'):
            check_counts('weights', 'lm_head.vocabulary_collapse', query, [])
        value['vocabulary_guards'] = {'site': 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'}
        check_counts('weights', 'lm_head.vocabulary_collapse', query, [])
        with self.assertRaisesRegex(AssertionError, 'NONOWNER_UNPROVEN'):
            check_counts('weights', 'weight.zero', query, [])

    def test_missing_rank_and_failed_target_do_not_pass(self):
        query = self.query(); query['ranks'].pop()
        with self.assertRaisesRegex(AssertionError, 'RANKS'):
            check_counts('weights', 'weight.zero', query, [])
        query = self.query(); query['ranks'][1]['value']['targets'][0]['failed'] = 1
        with self.assertRaisesRegex(AssertionError, 'NO_CONSUMER'):
            check_counts('weights', 'weight.zero', query, [])

    def test_physical_restoration_not_replaced_by_output_equality(self):
        before = [dict(rank=r, ok=True, value=dict(snapshots=[dict(bytes=4,
            before_sha256='a'*64, fault_sha256='b'*64)], vocabulary_guards={})) for r in (0, 1)]
        clean = dict(ranks=[dict(rank=r, ok=True, value=dict(restored=True,
            snapshots=[dict(bytes=4, before_sha256='a'*64, restored_sha256='a'*64)])) for r in (0, 1)])
        check_physical_restoration('weights', before, clean)
        clean['ranks'][1]['value']['snapshots'][0]['restored_sha256'] = 'b'*64
        with self.assertRaisesRegex(AssertionError, 'BYTES_NOT_RESTORED'):
            check_physical_restoration('weights', before, clean)

    def test_profile_names_keep_distinct_ranges(self):
        counts = {'weights': 8, 'logits': 4, 'communication': 1, 'attention': 2,
                  'kv_post': 10, 'kv_pre': 4, 'kv_misdirect': 2}
        all_names = []
        for group, count in counts.items():
            values = names(group); self.assertEqual(len(values), count); all_names.extend(values)
        self.assertEqual(len(all_names), len(set(all_names)))


if __name__ == '__main__':
    unittest.main()
