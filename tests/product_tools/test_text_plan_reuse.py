"""Row 18 lifecycle regressions on an existing CPU Q-norm inventory.

The reader and arithmetic checks live in test_composite_extensibility.
Exercise the actual Worker plan here, without registering a new entry.
"""
from unittest import TestCase
from unittest.mock import patch

from fault_injection.b3.service_catalogue import NORM
from fault_injection.b3.service_composite import CompositeSession
from fault_injection.b3.service_text_plan import text_plan
from fault_injection.b3.service_text_replica import ReplicaText
from fault_injection.b3.service_worker import Binding

import test_composite_extensibility as composite
from test_composite_extensibility import NORMALIZE
from test_text_replica import batch


class Reuse(TestCase):
    def setUp(self):
        fixture = composite.Extensibility()
        self.addCleanup(fixture.doCleanups)
        self.session, self.stamp = fixture._norm()
        self.binding = self.session.branches[NORM.key]
        self.runner = self.session.runner
        branch, = self.session.plan.branches
        self.assertIs(branch.binding, self.binding)
        self.assertEqual(self.session.plan.policy.method, 'release_private')
        owner = self.runner.owner
        objects = {id(o): o for o in (self.runner, owner, owner.q_norm, owner.rotary_emb)}
        self.originals = [(objects[key], slot, getattr(objects[key], slot), slot in vars(objects[key]))
                          for key, slot in branch.writers]
        self.assertEqual(len(self.originals), 6)

    def assert_released(self, result):
        self.assertTrue(result['restored'] and result['bytes_verified'] and result['idle_audit'])
        self.assertEqual(result['operands'], self.binding.before)
        self.assertFalse(any(result[k] for k in ('leases', 'owners', 'bindings', 'hooks')))
        self.assert_originals()

    def assert_originals(self):
        for obj, slot, original, owned in self.originals:
            self.assertEqual(getattr(obj, slot), original)
            self.assertEqual(slot in vars(obj), owned)

    def test_preparation_has_no_hooks_and_cannot_commit_another_operation(self):
        session = self.session
        before = session.step('drained', self.stamp, NORMALIZE, operation='first')
        self.assertEqual(before, dict(ready=True, branches={NORM.key:dict(ready=True)}))
        self.assert_originals()
        self.assertIsNone(self.binding.live)
        self.assertIsNone(session.key)
        with self.assertRaisesRegex(ValueError, 'COMBINED_BUSY'):
            session.step('drained', self.stamp, NORMALIZE, operation='first')
        with self.assertRaisesRegex(ValueError, 'COMBINED_OPERATION'):
            session.step('applied', self.stamp, NORMALIZE, operation='other')
        self.assert_released(session.step('rolled_back', self.stamp, NORMALIZE, operation='first'))
        with self.assertRaisesRegex(ValueError, 'COMBINED_ROLLBACK'):
            session.step('rolled_back', self.stamp, NORMALIZE, operation='first')

    def test_incomplete_install_compensates_once_before_outer_rollback(self):
        # Drop only the last slot. The real adapter installs its other hooks.
        # The generic pin check alone cannot prove this role's complete set.
        bind = ReplicaText._bind
        seen = []
        def missing_last(live, obj, slot, call):
            if slot == '_project_qkv_gate':
                seen.append(len(live.pins))
                return
            bind(live, obj, slot, call)

        session = self.session
        session.step('drained', self.stamp, NORMALIZE, operation='first')
        with patch.object(self.binding, 'step', wraps=self.binding.step) as steps:
            with patch.object(ReplicaText, '_bind', missing_last), self.assertRaisesRegex(ValueError, 'TEXT_PLAN_HOOKS'):
                session.step('applied', self.stamp, NORMALIZE, operation='first')
            self.assertEqual(seen, [len(self.originals)-1])
            self.assert_released(session.recovery[NORM.key])
            self.assertFalse(session.isolated)
            with self.assertRaisesRegex(ValueError, 'COMBINED_ROLLBACK'):
                session.step('rolled_back', self.stamp, NORMALIZE, operation='other')
            self.assert_released(session.step('rolled_back', self.stamp, NORMALIZE, operation='first'))
            self.assertEqual([call.args[0] for call in steps.call_args_list], ['applied', 'rolled_back'])
        with self.assertRaisesRegex(ValueError, 'COMBINED_STALE'):
            session.step('drained', self.stamp, NORMALIZE, operation='reused')
        retry = dict(self.stamp, generation=self.stamp['generation'] + 1)
        session.step('drained', retry, NORMALIZE, operation='retry')
        session.step('applied', retry, NORMALIZE, operation='retry')
        try:
            self.assertIs(session.branches[NORM.key], self.binding)
            self.assertEqual(len(self.binding.live.pins), len(self.originals))
            with self.assertRaisesRegex(ValueError, 'TEXT_BINDING_DRIFT'):
                text_plan(NORMALIZE, self.binding)
        finally:
            self.assert_released(session.step('rolled_back', retry, NORMALIZE, operation='retry'))

    def test_same_inventory_fresh_binding_and_generation_floor(self):
        first = self.session
        first.step('drained', self.stamp, NORMALIZE, operation='on')
        first.step('applied', self.stamp, NORMALIZE, operation='on')
        self.runner.execute_model(batch())
        snapshot = first.status()
        self.assertEqual(snapshot['branches'][NORM.key]['readers'], 1)
        off = dict(self.stamp, action='disable')
        with patch.object(self.binding.live, 'pending', object()):
            with self.assertRaisesRegex(ValueError, 'COMBINED_BINDING'):
                first.step('drained', off, NORMALIZE, operation='off')
        self.assertTrue(first.matches())
        first.step('drained', off, NORMALIZE, operation='off')
        self.assert_released(first.step('applied', off, NORMALIZE, operation='off'))

        # Build a fresh wrapper on the very same inventory. Neither discovery
        # nor an independent authorization belongs inside the plan adapter.
        previous = self.binding
        with patch.object(previous.ops, 'resolve', side_effect=AssertionError('unexpected discovery')):
            binding = Binding(self.runner, previous.target, ReplicaText, previous.ops, role=NORM)
            binding.site = previous.site
            next_plan = text_plan(NORMALIZE, binding)
            again = CompositeSession(next_plan, self.runner)
            self.assertEqual(first.plan.policy.witness, next_plan.policy.witness)
            with self.assertRaisesRegex(ValueError, 'COMPOSITE_HANDOFF'):
                first.transfer_idle(again, self.stamp['generation'])
            stamp = dict(self.stamp, generation=self.stamp['generation'] + 1)
            first.transfer_idle(again, stamp['generation'])
            with self.assertRaisesRegex(ValueError, 'COMBINED_STALE'):
                again.step('drained', self.stamp, NORMALIZE, operation='old')

            again.step('drained', stamp, NORMALIZE, operation='new')
            again.step('applied', stamp, NORMALIZE, operation='new')
            try:
                current = again.status()
                self.assertEqual(current['branches'][NORM.key]['readers'], 0)
                self.assertEqual(current['operation'], 'new')
                self.assertNotEqual(current['key'], snapshot['key'])
                with self.assertRaisesRegex(ValueError, 'COMBINED_BINDING'):
                    again.step('drained', off, NORMALIZE, operation='off')
                self.runner.execute_model(batch(key='fresh', positions=(0, 1)))
                self.assertEqual(again.status()['branches'][NORM.key]['readers'], 1)
            finally:
                stop = dict(stamp, action='disable')
                again.step('drained', stop, NORMALIZE, operation='clean')
                self.assert_released(again.step('applied', stop, NORMALIZE, operation='clean'))
        self.assert_released(again.audit())
