"""Row 18 lifecycle regressions on an existing CPU Q-norm inventory.

The reader and arithmetic checks live in test_composite_extensibility.
Exercise the actual Worker plan here, without registering a new entry.
"""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated_worker as dw
from dcatpfi_tools.service_dedicated_gate import save
from fault_injection.b3.service_catalogue import NORM
from fault_injection.b3.service_composite import CompositeSession
from fault_injection.b3.service_text_plan import TextSession, text_plan
from fault_injection.b3.service_text_replica import ReplicaText
from fault_injection.b3.service_worker import Binding

import test_composite_extensibility as composite
import test_text_replica as text
from test_composite_extensibility import NORMALIZE
from test_service_replicas import group
from test_text_replica import batch, framework_modules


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


class DedicatedRPC(TestCase):
    """Use real permit, selection, binding and Worker RPC on a CPU replica."""

    def setUp(self):
        case = self.case = text.Replica()
        self.addCleanup(case.doCleanups)
        case.setUp()
        rpc = self.rpc = dw.DedicatedWorker()
        self.index = 3  # non-contiguous world rank in the second engine
        x = rpc._dcat_service_identity = case.ids[self.index]
        runner = self.runner = rpc.model_runner = case.runners[self.index]
        runner.encoder_cache = NS(encoder_outputs={}, mm_features={})
        runner.reset_encoder_cache = lambda: None
        rpc.rank = x['replica']['worker_rank']
        parallel = NS()
        for axis in ('world', 'tp', 'dp', 'ep'):
            members = group(x['replica'][axis], x['rank'])
            setattr(parallel, 'get_'+axis+'_group', lambda members=members: members)
        self.enterContext(framework_modules({'torch_npu': NS(), 'vllm.distributed.parallel_state': parallel}))
        self.enterContext(patch.object(torch, 'npu', NS(synchronize=lambda: None), create=True))
        self.enterContext(patch.object(dw, 'environment', return_value=case.temp.parent))
        self.assertIs(rpc.dcat_service('identity', {})['identity'], x)
        case.inv[self.index] = rpc._dcat_text
        self.grant(NORMALIZE)

    def grant(self, name, generation=1):
        rows = self.case.grant(name)
        boots = self.case.boots
        record = self.rpc._dcat_text.resolve(name, boots)[0]
        self.data = dict(boots=boots, name=name, site=record['site'], permit=record['permit'],
                         witnesses={str(r['rank']): r['witness'] for r in rows})
        self.stamp = dict(service=self.case.owners.service, owner='dcat-'+'a'*32, generation=generation)

    def step(self, stage, *, disable=False, **kw):
        stamp = dict(self.stamp, action='disable' if disable else 'enable')
        op = stamp['action'] + str(stamp['generation'])
        data = dict(self.data, stamp=stamp, operation=op, outcome=stamp['action'])
        data.update(kw)
        key = [stamp['service'], stamp['owner'], stamp['generation'], data['name']]
        save(self.case.temp.parent / 'hold', dict(service=stamp['service'], stage=stage, key=key,
                                                 operation=op, action=stamp['action']))
        return self.rpc.dcat_visual_step(stage, data)

    def start(self):
        self.assertTrue(self.step('drained')['ready'])
        row = self.step('applied')
        self.assertTrue(row['armed'] and row['binding_verified'])
        self.assertNotIn('branches', row)
        self.assertTrue(self.step('verify')['binding_verified'])
        return self.rpc._dcat_binding

    def stop(self):
        self.assertTrue(self.step('drained', disable=True)['ready'])
        row = self.step('applied', disable=True)
        self.assertTrue(row['restored'] and row['bytes_verified'])
        self.assertTrue(self.step('verify', disable=True)['idle_audit'])
        return row['final']

    def test_rpc_matches_unwrapped_consumer_and_undo(self):
        # Direct legacy binding with this exact inventory, input and reader.
        baseline = self.runner.execute_model(batch())[0]
        old, off = self.case.bind(NORMALIZE, self.index)
        expected = self.runner.execute_model(batch())[0]
        report = old.snapshot()
        old.step('drained', off, NORMALIZE)
        old.step('applied', off, NORMALIZE)
        session = self.start()
        self.assertIsInstance(session, CompositeSession)
        self.assertIs(session.binding.ops, self.rpc._dcat_text)
        self.assertTrue(torch.equal(self.runner.execute_model(batch())[0], expected))
        self.assertFalse(torch.equal(baseline, expected))
        row = self.rpc.dcat_service('status', dict(boots=self.case.boots))
        self.assertEqual(row['report'], report)
        self.assertEqual((report['readers'], report['padding']), (1, 1))
        self.case.temp.chmod(0o600)
        self.case.temp.unlink()
        self.assertEqual(self.stop(), report)
        self.assertTrue(torch.equal(self.runner.execute_model(batch())[0], baseline))

    def test_rpc_reuse_rejects_stale_then_shares_generation_with_variance(self):
        first = self.start()
        self.stop()
        self.assertIn('COMBINED_STALE', self.step('drained')['error'])
        self.assertTrue(self.step('no_write')['no_write_proven'])
        self.assertTrue(self.step('verify')['idle_audit'])
        self.grant(NORMALIZE, 2)
        self.assertIs(self.start(), first)
        self.stop()
        self.grant('b3.row30.norm_variance_over', 3)
        variant = self.start()
        self.assertIsInstance(variant, TextSession)
        self.assertIs(variant.binding, first.binding)
        self.stop()
        self.grant(NORMALIZE, 3)
        self.assertIn('COMBINED_STALE', self.step('drained')['error'])
        self.assertTrue(self.step('no_write')['no_write_proven'])
        self.assertTrue(self.step('verify')['idle_audit'])

    def test_rpc_wrong_selection_and_compensation(self):
        self.assertTrue(self.step('drained')['ready'])
        session = self.rpc._dcat_binding
        self.assertIsInstance(session, TextSession)
        bad = self.step('applied', permit='wrong')
        self.assertTrue(bad['refused'])
        self.assertIn('TEXT_SELECTION_DRIFT', bad['error'])
        self.assertTrue(self.step('rolled_back')['idle_audit'])
        self.assertTrue(self.step('verify')['idle_audit'])
        self.grant(NORMALIZE, 2)
        self.assertTrue(self.step('drained')['ready'])
        original = ReplicaText._bind
        def incomplete(live, obj, slot, call):
            if slot != '_project_qkv_gate':
                original(live, obj, slot, call)
        with patch.object(ReplicaText, '_bind', incomplete):
            failure = self.step('applied')
        self.assertTrue(failure['refused'])
        self.assertIn('TEXT_PLAN_HOOKS', failure['error'])
        self.assertIsNone(session.binding.live)
        self.assertTrue(self.step('rolled_back')['restored'])
        self.assertEqual(self.step('verify')['report'], dict(idle=True, pins=0))

    def test_rpc_missing_plan_cannot_fall_back_to_unwrapped_install(self):
        self.assertTrue(self.step('drained')['ready'])
        session = self.rpc._dcat_binding
        with patch.object(self.rpc, '_dcat_binding', session.binding):
            failed = self.step('applied')
        self.assertTrue(failed['refused'])
        self.assertIn('TEXT_PLAN_MISSING', failed['error'])
        self.assertIsNone(session.binding.live)
        self.assertTrue(self.step('rolled_back')['idle_audit'])
        self.assertTrue(self.step('verify')['idle_audit'])
