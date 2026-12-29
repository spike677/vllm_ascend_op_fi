"""CPU-only simulation of pipeline placement. No PP support is enabled."""
from dataclasses import replace
import unittest

from fault_injection.b3.service_composite_placement import CompositePlacement, PipelineMember, Target


class PipelinePlacement(unittest.TestCase):
    def setUp(self):
        self.members = (PipelineMember(17, 'a', (17, 5)), PipelineMember(8, 'b', (8, 33)),
                        PipelineMember(5, 'c', (17, 5)), PipelineMember(33, 'd', (8, 33)))
        self.layers = CompositePlacement(('service', 'tester', 3, 'norm'), self.members, (
            Target('layers.2.input_norm', 0, (17, 8)), Target('layers.5.input_norm', 1, (5, 33))))
        # The observed TP order need not be the service roster order.
        self.head = CompositePlacement(('service', 'tester', 4, 'logits'), self.members,
                                       (Target('lm_head', 1, (33, 5)),))

    def replies(self, placement, phase, counts):
        return [dict(rank=m.rank, boot=m.boot, pp=list(m.pp), pp_stage=stage, key=list(placement.key),
                     operation='op', phase=phase, ok=True, bindings=list(hits), hits=hits)
                for m, stage, hits in zip(self.members, (0, 0, 1, 1), counts, strict=True)]

    def test_layers_use_measured_stage_and_keep_replicated_counts_separate(self):
        self.assertEqual([m.stage for m in self.members], [0, 0, 1, 1])
        rows = self.replies(self.layers, 'stop', [{'layers.2.input_norm': 3}, {'layers.2.input_norm': 3},
                                                  {'layers.5.input_norm': 1}, {'layers.5.input_norm': 1}])
        result = self.layers.review(rows, phase='stop', operation='op')
        self.assertEqual(result['control_only'], ())
        self.assertEqual(result['hits'], {'layers.2.input_norm': ((17, 3), (8, 3)),
                                          'layers.5.input_norm': ((5, 1), (33, 1))})
        rows[0]['bindings'] = ['layers.5.input_norm']
        with self.assertRaisesRegex(ValueError, 'TARGET_MISSING'):
            self.layers.review(rows, phase='stop', operation='op')

    def test_only_last_stage_owns_head_but_every_worker_must_reply(self):
        self.assertEqual(dict(self.head.local), {17: (), 8: (), 5: ('lm_head',), 33: ('lm_head',)})
        for phase in ('prepare', 'stop', 'rollback'):
            calls = 2 if phase == 'stop' else 0
            rows = self.replies(self.head, phase, [{}, {}, {'lm_head': calls}, {'lm_head': calls}])
            result = self.head.review(rows, phase=phase, operation='op')
            self.assertEqual(result['members'], (17, 8, 5, 33))
            self.assertEqual(result['control_only'], (17, 8))
            self.assertEqual(result['hits'], {'lm_head': ((33, calls), (5, calls))})
            for i in range(len(rows)):
                with self.subTest(phase=phase, missing=i), self.assertRaisesRegex(ValueError, 'MEMBER_MISSING'):
                    self.head.review(rows[:i] + rows[i+1:], phase=phase, operation='op')
            rows[0]['ok'] = False
            with self.assertRaisesRegex(ValueError, 'ACK'):
                self.head.review(rows, phase=phase, operation='op')

    def test_missing_target_is_not_an_idle_writer_or_a_control_only_stage(self):
        rows = self.replies(self.head, 'stop', [{}, {}, {'lm_head': 0}, {'lm_head': 4}])
        self.assertEqual(self.head.review(rows, phase='stop', operation='op')['hits']['lm_head'],
                         ((33, 4), (5, 0)))
        for i, change, code in (
            (2, dict(bindings=[], hits={}), 'TARGET_MISSING'),
            (0, dict(bindings=['lm_head'], hits={'lm_head': 0}), 'UNEXPECTED_TARGET'),
            (3, dict(bindings=['lm_head', 'lm_head']), 'UNEXPECTED_TARGET'),
            (1, dict(hits={'lm_head': 1}), 'HITS'), (2, dict(hits={}), 'HITS'),
            (3, dict(hits={'lm_head': True}), 'HITS'), (3, dict(hits={'lm_head': -1}), 'HITS'),
        ):
            altered = list(rows)
            altered[i] = dict(rows[i], **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, code):
                self.head.review(altered, phase='stop', operation='op')
        with self.assertRaisesRegex(ValueError, 'HITS'):
            self.head.review([dict(r, phase='prepare') for r in rows], phase='prepare', operation='op')

    def test_stale_reordered_or_cross_pipeline_receipts_fail(self):
        rows = self.replies(self.head, 'rollback', [{}, {}, {'lm_head': 0}, {'lm_head': 0}])
        bad = [rows[::-1], [rows[0], rows[0], *rows[2:]]]
        for change in (dict(pp=[17, 33]), dict(pp=[5, 17]), dict(pp_stage=1), dict(boot='other'),
                       dict(operation='old'), dict(key=['service', 'tester', 3, 'logits']), dict(phase='stop')):
            bad.append([dict(rows[0], **change), *rows[1:]])
        for altered in bad:
            with self.subTest(first=altered[0]), self.assertRaisesRegex(ValueError, 'MEMBER_IDENTITY|ACK'):
                self.head.review(altered, phase='rollback', operation='op')

    def test_incomplete_or_conflicting_manifest_rejected_before_prepare(self):
        head, = self.head.targets
        for targets in ((), (head, head), (replace(head, owners=()),), (replace(head, owners=(33, 33)),),
                        (replace(head, owners=(17, 8)),), (replace(head, owners=(33, 99)),)):
            with self.subTest(targets=targets), self.assertRaisesRegex(ValueError, 'TARGET'):
                replace(self.head, targets=targets)
        for members in (self.members[:-1], self.members + self.members[:1],
                        (replace(self.members[0], pp=(17, 33)), *self.members[1:])):
            with self.assertRaisesRegex(ValueError, 'GROUP'):
                replace(self.head, members=members)
