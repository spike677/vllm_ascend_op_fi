"""Counterexamples to deriving actual TP membership from a successful SUM."""
import unittest

from collective_members import member_cases, compare_samples
from test_replica_routes import Q, V


class MemberControls(unittest.TestCase):
    def test_noncontiguous_topology_and_all_seven_variants(self):
        for tp in (Q, V):
            outputs = compare_samples(tp, member_cases(tp))
            for group, entry in zip(tp, outputs):
                self.assertEqual(entry['members'], list(group))
                self.assertEqual(len(entry['different_words']), 7)
                self.assertGreater(min(entry['different_words'].values()), 0)
                self.assertFalse(entry['identical_operands_detect_replacement'])
                self.assertFalse(entry['order_proven_by_sum'] or entry['native_proven'])

    def test_sum_does_not_prove_member_order_or_local_operands(self):
        for kind in ('order', 'input', 'local', 'sum', 'type'):
            samples = member_cases(V)
            if kind == 'order': samples[1]['members'].reverse()
            if kind == 'input': samples[0]['inputs_bf16'].reverse()
            if kind == 'local': samples[0]['expected_local_bf16'] = samples[0]['inputs_bf16']
            if kind == 'sum': samples[0]['expected_sum_bf16'] = samples[1]['expected_sum_bf16']
            if kind == 'type': samples[0]['expected_sum_bf16'][1] = False
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                compare_samples(V, samples)

    def test_tp1_and_overlap(self):
        for tp in (((1,), (3,)), ((7, 1), (1, 3))):
            with self.assertRaises(ValueError):
                member_cases(tp)
