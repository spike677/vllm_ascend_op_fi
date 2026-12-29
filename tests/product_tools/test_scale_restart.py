"""CPU-only W8 half of a single-policy combined restart rehearsal."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_combined_scales as fixture
import test_ep_resident as resident_tests
from test_ep_column_call import Replay
from dcatpfi_tools.service_ep_resident import as_group
from dcatpfi_tools.service_ep_resident import POLICY
from fault_injection.b3 import service_scale_restart as scales
from fault_injection.b3.service_expert_scale_write import SCALE_NAME
from fault_injection.b3.service_persistent_spec import WEIGHT_NAME, persistent_spec
from fault_injection.b3.service_projection import PROJECTIONS
from fault_injection.b3.service_reload_evidence import bytes_of


def joint_grant(path, group):
    import time
    import hashlib
    from fault_injection.b3.service_scale_plan import grant_scope
    selection = grant_scope(**group, policy=POLICY)
    name = group['rows'][0]['name']
    record = dict(boots=selection['boots'], expires=int(time.time())+1440,
                  scope='isolated-development', targets={name: selection['witnesses']})
    if path.exists():
        path.chmod(0o600)
    path.write_text(json.dumps(record), encoding='utf-8')
    path.chmod(0o400)
    return dict(selection, permit=hashlib.sha256(path.read_bytes()).hexdigest())


class ScaleRestart(unittest.TestCase):
    def setUp(self):
        f = self.fixture = fixture.ScaleScope()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.group = dict(owners=f.owners, identities=f.ids, rows=f.rows, census=f.census)
        self.key = [f.owners.service, 'owner', 1, SCALE_NAME]
        self.epoch = dict(key=self.key, operation='on')
        self.work = [scales.LinearScaleRestart(q, r, row, policy=POLICY)
                     for (q, r), row in zip(f.pairs, f.rows, strict=True)]
        # A TP partition must agree with its DP peer, not the other TP slot.
        # Index copies span both groups. Simulate unversioned inference storage.
        for q, r in f.pairs:
            local = q.identity['tp'].index(q.identity['rank'])
            for (role, layer), pin in q.cache.pins.items():
                if role == 'experts':
                    continue
                module = pin.methods[0]
                factor = 1 if role == 'qsa_index' else 2 + local
                module.weight.data.fill_(factor)
                values = torch.arange(1, 1+module.weight_scale.numel()) * factor / 128
                module.weight_scale.data.copy_(values)
                module.weight_scale_fp32.data.copy_(module.weight_scale)

    def prepare(self):
        return json.loads(json.dumps([x.prepare(**self.epoch) for x in self.work]))

    def check(self, replies, **options):
        return scales.verify_group(replies, **self.group, **self.epoch, **options)

    def test_device_record_format_and_extent_are_not_interchangeable(self):
        base = dict(nbytes=1024, sha256='b' * 64, storage_units=512, element_bytes=2,
                    backing_bytes=1024, format=2, packed_nz_int32=False)
        for label, size in ((None, 1), ('bfloat16', 2), ('float32', 4)):
            record = dict(base, format=29 if label is None else 2, element_bytes=size,
                          storage_units=1024//size)
            self.assertTrue(scales.valid_extent(record, cpu=False, scale=label))
            self.assertFalse(scales.valid_extent(record, cpu=True, scale=label))
            for wrong in (dict(packed_nz_int32=True), dict(backing_bytes=1032), dict(storage_units=1),
                          dict(format=2 if label is None else 29), dict(element_bytes=True),
                          dict(nbytes=-1), dict(sha256='unknown')):
                self.assertFalse(scales.valid_extent(dict(record, **wrong), cpu=False, scale=label))
        self.assertFalse(scales.valid_extent(dict(sha256='a'*64, nbytes=1024, format='cpu'), cpu=False))

    def test_full_primary_and_index_restart_only(self):
        with patch('fault_injection.b3.service_projection.PersistentOperands.prepare',
                   side_effect=AssertionError('no snapshots')), patch(
                       'fault_injection.b3.service_projection_snapshots.SnapshotSet.__init__',
                       side_effect=AssertionError('no undo set')):
            ready = self.prepare()
            self.check(ready)
            before = {}
            for w in self.work:
                for pin in w.entries.values():
                    m = pin.methods[0]
                    expected = (m.weight_scale.float().abs().amax() * PROJECTIONS[SCALE_NAME].gain).bfloat16()
                    before[id(m)] = bytes_of(m.weight), expected
            committed = [w.install(ready, **self.group) for w in self.work]
            self.check(committed, phase='applied', prepared=ready)
            stopped = [w.stop(key=self.key, operation='off') for w in self.work]
            result = self.check(stopped, phase='stopped', prepared=ready, stop_operation='off')
        self.assertEqual(result['members'], list(self.fixture.owners.members))
        self.assertFalse(result['release_allowed'] or result['recovery_proven'])
        self.assertIsNone(result['actual_consumption'])
        for w, row in zip(self.work, stopped, strict=True):
            self.assertTrue(row['restart_required'] and row['isolation_required'] and row['stop_verified'])
            self.assertFalse(row['restart_authorized'] or row['counts_as_online_clean'])
            self.assertEqual(row['written'], len(w.receipt['fields']))
            self.assertEqual({p.role for p in w.entries.values()}, {'qkv', 'qsa_index'})
            for pin in w.entries.values():
                m = pin.methods[0]
                codes, expected = before[id(m)]
                self.assertEqual(bytes_of(m.weight), codes)
                self.assertTrue(torch.equal(m.weight_scale, expected.expand_as(m.weight_scale)))
                self.assertTrue(torch.equal(m.weight_scale.float(), m.weight_scale_fp32))
            with self.assertRaisesRegex(ValueError, 'STATE'):
                w.install(ready, **self.group)
        for issue in ('release_allowed', 'counts_as_online_clean', 'recovery_proven', 'restart_authorized'):
            forged = deepcopy(stopped)
            forged[-1][issue] = True
            with self.assertRaisesRegex(ValueError, 'IDENTITY'):
                self.check(forged, phase='stopped', prepared=ready, stop_operation='off')

    def test_rejects_implicit_or_mixed_strategy(self):
        for policy in (None, 'RELOAD', fixture.scales.STRATEGY):
            with self.assertRaisesRegex(ValueError, 'EXPLICIT'):
                scales.LinearScaleRestart(*self.fixture.pairs[0], self.fixture.rows[0], policy=policy)

    def test_member_generation_and_sites_before_first_copy(self):
        ready = self.prepare()
        for bad in (ready[:-1], list(reversed(ready)), ready[:-1] + [ready[0]]):
            with self.assertRaisesRegex(ValueError, 'IDENTITY|GROUP'):
                self.check(bad)
        for k, v in [('operation', 'other'), ('boot', 'next'), ('binding', ready[0]['binding']),
                     ('key', [self.key[0], 'owner', 2, SCALE_NAME]), ('policy', 'RELOAD')]:
            bad = deepcopy(ready)
            bad[-1][k] = v
            with self.assertRaisesRegex(ValueError, 'IDENTITY'):
                self.check(bad)
        with self.assertRaisesRegex(ValueError, 'GROUP'):
            self.work[0].install(ready[:-1], **self.group)
        self.assertEqual(self.work[0].status()['attempted'], 0)

    def test_copy_divergence_rejects_before_commit(self):
        q, _ = self.fixture.pairs[-1]
        pin = next(p for p in q.cache.pins.values() if p.role == 'qsa_index')
        pin.methods[0].weight.data.fill_(5)
        prepared = self.prepare()
        with self.assertRaisesRegex(ValueError, 'QSA_REPLICA_CONTENT'):
            self.work[0].install(prepared, **self.group)
        self.assertEqual(self.work[0].attempted, 0)

    def test_live_binding_is_rechecked_and_copies_cannot_alias(self):
        ready = self.prepare()
        w = self.work[0]
        a, b = [p.methods[0] for p in w.entries.values() if p.role == 'qkv'][:2]
        b.weight_scale = a.weight_scale
        with self.assertRaisesRegex(ValueError, 'STORAGE_CHANGED'):
            w.install(ready, **self.group)
        self.assertEqual(w.attempted, 0)

    def test_derived_and_code_drift(self):
        ready = self.prepare()
        for w, field, error in zip(self.work, ('weight_scale_fp32', 'weight'), ('FP32', 'STALE')):
            obj = next(iter(w.entries.values())).methods[0]
            getattr(obj, field).data.zero_()
            with self.assertRaisesRegex(ValueError, error):
                w.install(ready, **self.group)
            self.assertEqual(w.attempted, 0)

    def test_local_partial_copy_keeps_isolation_without_local_undo(self):
        ready = self.prepare()
        w = self.work[0]
        module = next(iter(w.entries.values())).methods[0]
        first = bytes_of(module.weight_scale)
        copy = torch.Tensor.copy_

        def skip_derived(t, *args, **kwargs):
            if t is module.weight_scale_fp32:
                return t
            return copy(t, *args, **kwargs)

        with patch.object(torch.Tensor, 'copy_', skip_derived):
            with self.assertRaisesRegex(ValueError, 'LINEAR_RESTART_COPY'):
                w.install(ready, **self.group)
        status = w.status()
        self.assertNotEqual(first, bytes_of(module.weight_scale))
        self.assertEqual((status['attempted'], status['written']), (2, 1))
        self.assertTrue(status['partial_write'] and status['isolation_required'] and status['restart_required'])
        self.assertFalse(status['release_allowed'] or status['stop_verified'] or status['recovery_proven'])
        with self.assertRaisesRegex(ValueError, 'STOP'):
            w.stop(key=self.key, operation='off')
        with self.assertRaisesRegex(ValueError, 'STATE'):
            w.install(ready, **self.group)

    def test_stop_checks_generation_and_unchanged_weight_codes(self):
        ready = self.prepare()
        w = self.work[0]
        w.install(ready, **self.group)
        for key, op in ((self.key, 'on'), ([self.key[0], 'other', 1, SCALE_NAME], 'off')):
            with self.assertRaisesRegex(ValueError, 'STOP'):
                w.stop(key=key, operation=op)
        obj = next(iter(w.entries.values())).methods[0]
        obj.weight.data.zero_()
        with self.assertRaisesRegex(ValueError, 'READBACK'):
            w.stop(key=self.key, operation='off')
        self.assertTrue(w.status()['isolation_required'])
        self.assertFalse(w.status()['stop_verified'])

    def test_applied_w4_then_w8_joint_readback_and_stop(self):
        self.joint_cycle()

    def test_weight_w4_then_w8_joint_readback_and_stop(self):
        from dcatpfi_tools.service_combined import ScalePair
        f = self.fixture
        pairs = [ScalePair.bind(q, w.report, name=WEIGHT_NAME) for q, w in f.pairs]
        f.pairs = [(p.linear, p.resident) for p in pairs]
        self.group['rows'] = f.rows = [p.receipt() for p in pairs]
        self.work = [scales.LinearScaleRestart(p.linear, p.resident, row, policy=POLICY)
                     for p, row in zip(pairs, f.rows, strict=True)]
        for p in pairs:
            # A saturated index copy is still in scope but contributes no changed codes.
            index = next(x for x in p.linear.cache.pins.values() if x.role == 'qsa_index')
            index.methods[0].weight.data.fill_(127)
            for pin in p.linear.cache.pins.values():
                if pin.role == 'qkv':
                    pin.methods[0].weight.data.view(-1)[:4] = torch.tensor([-128, 31, 32, 127])
        # Even a self-consistent reduced selection cannot stand in for a full one.
        from fault_injection.b3.service_combined_scales import _proof, preflight
        for all_fields in (False, True):
            missing = deepcopy(f.rows)
            fields = missing[-1]['fields']
            if all_fields:
                fields.clear()
            else:
                fields.popitem()
            missing[-1]['binding'] = _proof(missing[-1], f.ids[-1], WEIGHT_NAME)
            with self.assertRaisesRegex(ValueError, 'COMBINED_WEIGHT_FIELDS'):
                preflight(missing, f.owners, f.ids, WEIGHT_NAME, census=f.census, policy=POLICY)
        self.assertTrue(all(w.attempted == 0 and w.resident.phase == 'idle' for w in self.work))
        self.joint_cycle()

    def joint_cycle(self):
        from dcatpfi_tools.service_dedicated_gate import read_record, save
        f = self.fixture
        name = f.rows[0]['name']
        spec = persistent_spec(name)
        # The existing controller fixture passes NAME into ExpertWriteGroup.review.
        # Only the routed ballot uses the W4 variant. The ingress holds the service key.
        with patch.object(fixture, 'NAME', spec.routed_name):
            ctrl, ctx = f.controller()
        tx = ctrl.column_commit
        self.key = [ctx.service, ctx.owner, ctx.generation, name]
        self.assertEqual(tx.group.name, spec.routed_name)
        self.assertEqual(tx.group.restart_key, (*spec.routed_key(self.key), ctx.prefix))
        if name != spec.routed_name:
            hold = ctrl.gate.root / 'hold'
            save(hold, dict(read_record(hold), key=self.key))
        op = tx.group.operation
        self.epoch = dict(key=self.key, operation=op)
        from fault_injection.b3.service_composite import CompositeSession
        from fault_injection.b3.service_scale_plan import RestartScales
        from fault_injection.b3.service_combined_scales import declare_restart
        declaration = declare_restart(ctrl, f.rows, ctx, policy=POLICY)
        self.assertEqual(declaration.policy, POLICY)
        residents = [r for q, r in f.pairs]
        file = ctrl.gate.root / 'permit.json'
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_TRIAL_FILE=str(file)))
        self.addCleanup(lambda: file.chmod(0o600) if file.exists() else None)
        grant = resident_tests.ResidentCases.grant(
            NS(owners=residents, boots=ctrl.boots, file=file, view=dict(identity=f.ids),
               rows=f.rows, census=f.census), spec.routed_name)

        # A routed-only permit cannot authorize W8, including the older W4-only alias.
        with self.assertRaisesRegex(ValueError, 'SCALE_RESTART_GRANT'):
            RestartScales(self.work[0], ctx, op, grant, self.group)
        old = grant
        grant = joint_grant(file, self.group)
        self.assertEqual(set(json.loads(file.read_bytes())['targets']), {name})
        for bad in (dict(grant, site=old['site']), dict(grant, witnesses=old['witnesses']),
                    dict(grant, boots=old['witnesses']), dict(grant, permit=old['permit'])):
            with self.assertRaisesRegex(ValueError, 'SCALE_RESTART_GRANT'):
                RestartScales(self.work[0], ctx, op, bad, self.group)
        self.assertTrue(all(w.attempted == 0 and w.resident.phase == 'idle' for w in self.work))
        policies = [RestartScales(w, ctx, op, grant, self.group) for w in self.work]
        self.assertTrue(all(list(p.key) == self.key for p in policies))
        sessions = [CompositeSession(p.plan(), w.linear.runner) for p,w in zip(policies, self.work)]
        def step(session, phase, context=ctx, token=op):
            return session.step(phase, context.stamp(), name, operation=token)['branches']

        with self.assertRaisesRegex(ValueError, 'SCALE_RESTART_TRANSITION'):
            step(sessions[0], 'drained', token='foreign')
        ready = resident_tests.wire([step(s, 'drained')['linear'] for s in sessions])
        self.check(ready)
        with self.assertRaisesRegex(ValueError, 'RESTART_GROUP'):
            policies[0].vote(ready[:-1], as_group(tx.group))
        self.assertTrue(all(w.attempted == 0 and w.resident.phase == 'proposal' for w in self.work))
        # Validate even after preparation. Keep the original permit for the remaining fixture.
        with patch('fault_injection.b3.service_admission.permit', return_value=old['permit']):
            with self.assertRaisesRegex(ValueError, 'SCALE_RESTART_GRANT'):
                policies[0].check_grant(residents[0],ctx,spec.routed_name,op,grant)
        with self.assertRaisesRegex(ValueError, 'SCALE_RESTART_GRANT'):
            policies[0].check_grant(residents[1],ctx,spec.routed_name,op,grant)
        self.assertTrue(all(w.attempted == 0 and w.resident.phase == 'proposal' for w in self.work))
        votes = resident_tests.wire([p.vote(ready, as_group(tx.group)) for p in policies])
        tx.prepare(votes)
        routed = resident_tests.wire([p.commit_owner(votes) for p in policies])
        tx.wrote(routed)
        for p in policies:
            p.accept(routed)
        originals = {}
        if name == WEIGHT_NAME:
            for w in self.work:
                for pin in w.entries.values():
                    m = pin.methods[0]
                    originals[id(m)] = (m.weight.int(), bytes_of(m.weight_scale), bytes_of(m.weight_scale_fp32))
            self.assertTrue(originals)
            self.assertTrue(all(sum(layer['changed_codes'] for layer in r['layers']) > 0 for r in routed))
        off = replace(ctx, action='disable')
        applied, attached, stops, stopped = [], [], [], []
        # Four isolated Worker processes are represented by four nested
        # environments. Keep each one alive until its own hooks are removed.
        from dcatpfi_tools import service_ep_scale as scale
        stacks = []
        for session, resident in zip(sessions, residents,strict=True):
            stack = self.enterContext(ExitStack())
            stacks.append(stack)
            for attr in (scale.GMM,'npu_moe_token_unpermute'):
                ops = resident.inventory.ops
                stack.enter_context(patch.object(ops, attr, getattr(ops,attr,None), create=True))
            Replay(resident.reader, stack)
            row = step(session, 'applied')
            applied.append(row['linear'])
            attached.append(row['expert'])
        tx.attached(attached)
        self.check(applied, phase='applied', prepared=ready)
        if name == WEIGHT_NAME:
            for w in self.work:
                self.assertEqual({p.path+'.weight' for p in w.entries.values()}, set(w.receipt['fields']))
                self.assertEqual(sum(s['unchanged_blocks'] for s in w.blocks.values()), 1)
                for pin in w.entries.values():
                    m = pin.methods[0]
                    before, scale_fp, derived_fp = originals[id(m)]
                    expected = (before + spec.linear.gain).clamp(-128, 127).to(torch.int8)
                    self.assertTrue(torch.equal(m.weight, expected))
                    self.assertEqual(w.blocks[pin.path+'.weight']['changed_codes'],
                                     int(torch.count_nonzero(before != expected)))
                    self.assertEqual((bytes_of(m.weight_scale), bytes_of(m.weight_scale_fp32)),
                                     (scale_fp, derived_fp))
            self.assertTrue(all(tuple(r.binding) == spec.routed_key(self.key) for r in residents))
            block = next(iter(applied[-1]['blocks'].values()))
            for key, value in [('written_blocks', 99), ('versions', -1), ('changed_codes', False)]:
                with patch.dict(block, {key:value}), self.assertRaisesRegex(ValueError, 'CODE_BLOCKS'):
                    self.check(applied, phase='applied', prepared=ready)
        self.assertEqual(routed, tx.applied)
        self.assertTrue(all(a['routed']['binding'] != b['applied_binding']
                            for a, b in zip(applied, routed, strict=True)))
        # Reconcile in canonical order even when terminal replies arrive reversed.
        for p, session, stack in reversed(list(zip(policies, sessions, stacks, strict=True))):
            self.assertEqual(session.status()['key'],self.key)
            p.stopping(off, 'off')
            step(session, 'drained', off, 'off')
            result = session.step('applied', off.stamp(), name, operation='off')
            self.assertTrue(session.isolated and result['stopped'] and result['restart_required'])
            self.assertFalse(result['restored'] or result['release_allowed'])
            stops.insert(0,result['branches']['expert'])
            stopped.insert(0,result['branches']['linear'])
            with self.assertRaisesRegex(ValueError, 'COMBINED_NOT_IDLE'):
                session.audit()
            stack.close()

        def verify(routed_stops, terminal):
            return scales.verify_stops(tx, off, 'off', applied, terminal, routed_stops,
                                       prepared=ready, **self.group)

        self.assertRaisesRegex(ValueError, 'EP_STOP_RECEIPT', tx.group.stopped, routed,
                               stops, ctx=off, operation='off')
        result = verify(stops, stopped)
        self.assertFalse(result['release_allowed'] or result['recovery_proven'] or result['restart_authorized'])
        self.assertTrue(result['isolation_required'] and result['routed']['stop_proven'])
        self.assertEqual(tx.phase, 'attached')  # pure verifier cannot release or advance the transaction
        with patch.object(tx, 'attachments', '0'*64):
            with self.assertRaisesRegex(ValueError, 'ROUTED_TRANSACTION'):
                verify(stops, stopped)
        for partial in (stops[:-1], [*stops[:-1], stops[0]]):
            with self.assertRaisesRegex(ValueError, 'EP_STOP_'):
                verify(partial, stopped)
        with patch.dict(stopped[-1]['routed'], measured='0'*64):
            with self.assertRaisesRegex(ValueError, 'ROUTED_LINK'):
                verify(stops, stopped)
        with patch.dict(stopped[0], partial_write=True):
            with self.assertRaisesRegex(ValueError, 'IDENTITY'):
                verify(stops, stopped)
        with patch.dict(stopped[0]['readback'], codes={}):
            with self.assertRaisesRegex(ValueError, 'READBACK'):
                verify(stops, stopped)
