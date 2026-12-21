"""Exercise the real restart writer and QSA hooks on small, CPU-only tensors."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_projection_manifest as manifest
import test_scale_restart as fixture
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_qsa_production import QsaProduction
from fault_injection.b3.service_reload_evidence import bytes_of
from fault_injection.b3.service_scale_reader import (
    LinearScaleReader, _device_targets, _physical, make_scale_session)


class DynamicCPU:
    act_quant_type = torch.int8

    def prepare_input_for_overlap(self, layer, x):
        return sys.modules['torch_npu'].npu_dynamic_quant(x, dst_type=torch.int8)

    def apply(self, layer, x):
        ops = sys.modules['torch_npu']
        codes, scales = x if isinstance(x, tuple) else ops.npu_dynamic_quant(x, dst_type=torch.int8)
        return ops.npu_quant_matmul(codes, layer.weight, layer.weight_scale,
                                    pertoken_scale=scales)


def quant(x, *, dst_type):
    scale = x.float().abs().amax(dim=1) / 127
    return torch.round(x / scale[:, None]).to(dst_type), scale


class ScaleReaders(unittest.TestCase):
    def setUp(self):
        def scheme_init(obj):
            obj.quant_method = DynamicCPU()
        self.enterContext(patch.object(manifest.Scheme, '__init__', scheme_init))
        case = self.case = fixture.ScaleRestart()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.ops = case.fixture.ops
        self.ops.npu_dynamic_quant = quant
        self.ops.npu_quant_matmul = self.qmm
        self.calls = []
        self.work = case.work[0]
        self.prepared = case.prepare()

    def qmm(self, x1, x2, scale, *, pertoken_scale):
        # Execute the CPU reference on the arguments, never on the module attributes.
        value = (x1.int() @ x2.int()).float() * pertoken_scale[:, None] * scale.float()
        self.calls.append((x2, scale, bytes_of(scale), value))
        return value

    def start(self, work=None):
        work = self.work if work is None else work
        work.install(self.prepared, **self.case.group)
        return LinearScaleReader(work, **self.case.epoch)

    def test_readback_alone_and_stopped_instances_have_no_reader_claim(self):
        with self.assertRaisesRegex(ValueError, 'ACTIVATION'):
            LinearScaleReader(self.work, **self.case.epoch)
        reader = self.start()
        wrong = [*self.work.key]
        wrong[2] += 1
        for key, operation in ((wrong, 'on'), (self.work.key, 'other')):
            with self.assertRaisesRegex(ValueError, 'ACTIVATION'):
                LinearScaleReader(self.work, key=key, operation=operation)
        reader.begin()
        self.assertFalse(reader.end()['consumed'])
        self.assertFalse(reader.report()['cpu_qmm'])
        self.assertEqual(len(reader.report()['unobserved']), len(self.work.entries))
        self.assertIsNone(self.work.status()['actual_consumption'])
        terminal = self.work.stop(key=self.case.key, operation='off')
        self.assertTrue(terminal['restart_required'])
        self.assertFalse(terminal['recovery_proven'])
        with self.assertRaisesRegex(ValueError, 'GENERATION'):
            reader.begin()

    def test_real_four_member_reads_through_shared_and_local_qsa_calls(self):
        self.enterContext(patch.object(torch, 'npu', NS(current_stream=lambda: NS(npu_stream=7)),
                                       create=True))
        committed = []
        for work in self.case.work:
            reader = self.start(work)
            committed.append(work.status())
            runner = reader.runner
            runner.req_states.req_id_to_index = {'first': 31, 'second': 0}
            runner.prepare_cpu = lambda _: NS(req_ids=['first','second'], num_reqs=2,
                idx_mapping_np=np.array([31,0]), num_scheduled_tokens=np.array([2,1]),
                query_start_loc_np=np.array([0,2,3]), num_tokens=3, num_draft_tokens=0)
            x = torch.ones(4, 8, dtype=torch.bfloat16)
            x[3] = 19  # physical pad must not become a business index row
            def forward(schedule, dummy_run, is_profile):
                outputs = []
                for main, side in reader.shared.items():
                    a, b = reader.modules[main], reader.modules[side]
                    left, right = a.quant_method.quant_method, b.quant_method.quant_method
                    if schedule.shared:
                        raw = left.prepare_input_for_overlap(a, x)
                        outputs.append(left.apply(a, raw))
                        outputs.append(right.apply(b, tuple(t[:3] for t in raw)))
                    else:
                        outputs.append(left.apply(a, x))
                        outputs.append(right.apply(b, x[:3]))
                return outputs
            runner.execute_cpu = forward
            session = QsaProduction(reader, self.ops)
            session.attach()
            try:
                self.calls.clear()
                for shared in (True, False):
                    outputs = runner.execute_model(NS(num_scheduled_tokens={'first':2, 'second':1},
                                                      shared=shared))
                    self.assertEqual(len(outputs), len(reader.modules))
                report = json.loads(json.dumps(session.report()))
            finally:
                session.detach()
            self.assertTrue(session.report()['idle'])
            self.assertEqual(len(self.calls), 2*len(reader.modules))
            self.assertEqual(report['routes'], dict(shared=len(reader.shared), local=len(reader.modules)))
            self.assertEqual(report['events']['persistent_reads'], len(self.calls))
            self.assertEqual(report['events']['persistent_rows'], 3 * len(self.calls))
            self.assertEqual(set(report['changed_rows'].values()), {0})
            self.assertFalse(report['unobserved'])
            self.assertEqual(set(report['cpu_qmm']), {p+'.weight_scale' for p in reader.modules})
            for weight, scale, measured, output in self.calls:
                path, = [p for p, obj in reader.modules.items() if obj.weight is weight]
                field = path + '.weight_scale'
                self.assertIs(reader.modules[path].weight_scale, scale)
                self.assertEqual(work.readback['scales'][field], measured)
                self.assertNotEqual(work.proposal['before'][field], measured)
                self.assertEqual(report['cpu_qmm'][field], dict(calls=2, valid=6,
                    physical=8 if path in reader.shared else 6, sha256=measured['sha256']))
                reference = torch.ones((3,8)) @ weight.float() * scale.float()
                torch.testing.assert_close(output[:3], reference)
            self.assertEqual(work.verify(), committed[-1])
            self.assertTrue(report['isolation_required'] and report['restart_required'])
            for flag in ('restart_authorized', 'qualification_granted', 'release_allowed',
                         'device_consumption_proven', 'recovery_proven', 'counts_as_online_clean'):
                self.assertFalse(report[flag])
        proof = self.case.check(committed, phase='applied', prepared=self.prepared)
        self.assertIsNone(proof['actual_consumption'])

    def packet(self, reader, *, shared=False):
        reader.begin()
        m = reader.modules[next(iter(reader.shared))]
        x = torch.ones(4,8)
        raw = quant(x, dst_type=torch.int8)
        codes, scales = reader.produce(m, x, raw, [Span('A',0,3)], 7,
                                       prepared=shared, prefix=3 if shared else None)
        self.assertIs(codes, raw[0])
        self.assertIs(scales, raw[1])
        return m, dict(x1=codes, x2=m.weight, scale=m.weight_scale, pertoken_scale=scales)

    def test_wrong_scale_codes_packet_and_operator_never_invoked(self):
        self.start()
        for scenario, reason in (('copy','WEIGHTS'), ('fp32','WEIGHTS'), ('codes','WEIGHTS'),
                                 ('token','READER_PAIR'), ('operator','OPERATOR')):
            with self.subTest(scenario=scenario):
                reader = LinearScaleReader(self.work, **self.case.epoch)
                m, kw = self.packet(reader)
                op = self.ops.npu_quant_matmul
                if scenario == 'copy':
                    kw['scale'] = kw['scale'].clone()
                elif scenario == 'fp32':
                    kw['scale'] = m.weight_scale_fp32
                elif scenario == 'codes':
                    kw['x2'] = kw['x2'].clone()
                elif scenario == 'token':
                    kw['pertoken_scale'] = kw['pertoken_scale'].clone()
                else:
                    op = lambda *a, **k: self.fail('unbound QMM')
                with self.assertRaisesRegex(ValueError, reason):
                    reader.consume(m, 7, op, **kw)
                with self.assertRaises(ValueError):
                    reader.end()
                self.assertFalse(reader.report()['cpu_qmm'])
        self.assertEqual(self.calls, [])

    def test_only_the_bound_cpu_operator_and_generation_may_receive_the_packet(self):
        reader = self.start()
        with patch.dict(reader.identity, hardware='unverified'):
            with self.assertRaisesRegex(ValueError, 'READER_SCOPE'):
                LinearScaleReader(self.work, **self.case.epoch)
        with patch.object(self.ops, 'npu_quant_matmul', None):
            with self.assertRaisesRegex(ValueError, 'QMM_OPERATOR'):
                reader.begin()
        with patch.object(self.work.resident, 'phase', 'uncertain'):
            with self.assertRaisesRegex(ValueError, 'READER_ROUTED'):
                reader.begin()
        m, kw = self.packet(reader)
        with patch.object(self.work, 'operation', 'stale'):
            with self.assertRaisesRegex(ValueError, 'READER_GENERATION'):
                reader.consume(m, 7, self.ops.npu_quant_matmul, **kw)
        with self.assertRaises(ValueError):
            reader.end()
        self.assertFalse(reader.report()['cpu_qmm'])
        self.assertEqual(self.calls, [])

    def test_unversioned_pre_call_drift_or_post_call_modification(self):
        for work, field, after in zip(self.case.work,
                ('weight','weight_scale','weight_scale_fp32','weight_scale'),
                (False,False,False,True), strict=True):
            with self.subTest(field=field, after=after):
                def mutating(*args, **kw):
                    result = self.qmm(*args, **kw)
                    kw['scale'].data.zero_()
                    return result
                self.ops.npu_quant_matmul = mutating if after else self.qmm
                reader = self.start(work)
                m, kw = self.packet(reader)
                if not after:
                    getattr(m, field).data.zero_()
                with self.assertRaisesRegex(ValueError, 'DRIFT_'+field):
                    reader.consume(m, 7, self.ops.npu_quant_matmul, **kw)
                with self.assertRaises(ValueError):
                    reader.end()
                self.assertFalse(reader.report()['cpu_qmm'])
                with self.assertRaisesRegex(ValueError, 'READBACK'):
                    work.verify()
                self.assertEqual(work.phase, 'uncertain')
        self.assertEqual(len(self.calls), 1)

    def test_missing_index_and_operator_failure_do_not_complete_a_step(self):
        reader = self.start()
        m, kw = self.packet(reader, shared=True)
        reader.consume(m, 7, self.ops.npu_quant_matmul, **kw)
        with self.assertRaisesRegex(ValueError, 'UNCONSUMED'):
            reader.end()
        self.assertFalse(reader.report()['cpu_qmm'])
        def failed(**kw):
            self.calls.append('failed')
            raise RuntimeError('CPU QMM failed')
        self.ops.npu_quant_matmul = failed
        reader = LinearScaleReader(self.work, **self.case.epoch)
        m, kw = self.packet(reader)
        with self.assertRaisesRegex(RuntimeError, 'CPU QMM failed'):
            reader.consume(m, 7, failed, **kw)
        with self.assertRaises(ValueError):
            reader.consume(m, 7, failed, **kw)
        with self.assertRaises(ValueError):
            reader.end()
        self.assertFalse(reader.report()['cpu_qmm'])
        self.assertEqual(self.calls.count('failed'), 1)

    def session(self):
        self.enterContext(patch.object(torch, 'npu', NS(current_stream=lambda: NS(npu_stream=7)),
                                       create=True))
        self.work.install(self.prepared, **self.case.group)
        return make_scale_session(self.work, **self.case.epoch)

    def prepare_forward(self, session, trial=None, *, attached=False):
        reader = session.dispatch
        runner = reader.runner
        self.assertEqual(bool(session.pins), attached)
        if not attached:
            self.assertEqual(runner.execute_model, reader.work.linear.execute)
        runner.req_states.req_id_to_index = {'request': 0}
        n = trial.source_len if trial else 3
        runner.prepare_cpu = lambda _: NS(req_ids=['request'], num_reqs=1, idx_mapping_np=np.array([0]),
            num_scheduled_tokens=np.array([n]), query_start_loc_np=np.array([0,n]),
            num_tokens=n, num_draft_tokens=0)
        x = torch.ones(n + n%2, 8, dtype=torch.bfloat16)
        def forward(schedule, dummy_run, is_profile):
            if not schedule.total_num_scheduled_tokens:
                return
            for main, side in reader.shared.items():
                a, b = reader.modules[main], reader.modules[side]
                left, right = a.quant_method.quant_method, b.quant_method.quant_method
                raw = left.prepare_input_for_overlap(a, x)
                left.apply(a, raw)
                right.apply(b, tuple(t[:n] for t in raw))
            if trial:
                for mlp in trial.layers:
                    mlp.forward()
        runner.execute_cpu = forward
        return runner, NS(total_num_scheduled_tokens=n, num_scheduled_tokens={'request':n})

    def test_replica_reader_reuses_runner_and_skips_dummy_and_empty(self):
        session = self.session()
        reader = session.dispatch
        runner, scheduler = self.prepare_forward(session)
        empty = NS(total_num_scheduled_tokens=0, num_scheduled_tokens={})
        session.attach()
        try:
            with self.assertRaisesRegex(ValueError, 'DETACH'):
                session.verify_detached()
            runner.execute_model(empty)
            runner.execute_model(scheduler, dummy_run=True)
            self.assertFalse(session.report()['cpu_qmm'])
            for _ in range(3):
                runner.execute_model(scheduler)
            self.assertFalse(session.report()['detached_verified'])
        finally:
            session.detach()
        report = json.loads(json.dumps(session.verify_detached()))
        self.assertEqual(len(self.calls), 4 * len(reader.modules))
        self.assertEqual(report['steps'], 3)
        self.assertEqual(report['readers'], 3 * len(reader.modules))
        self.assertTrue(report['idle'] and report['detached_verified'])
        self.assertEqual(report['replica_axis'], dict(engine=reader.identity['replica']['engine'],
                         dummy=1, no_forward=1, omitted=1, steps=[dict(counts=[3],slots=[0])]*2))
        self.assertFalse(report['npu_qmm'] or report['device_consumption_proven']
                         or report['kernel_call_proven'] or report['release_allowed'])
        with self.assertRaisesRegex(ValueError, 'ENTRY'):
            session.attach()
        with self.assertRaisesRegex(ValueError, 'DETACH'):
            session.verify_detached()

    def test_joint_columns_keep_remote_w4_on_idle_w8_worker(self):
        self.replay_reader(False)

    def test_combined_plan_owns_both_readers_until_terminal_stop(self):
        self.replay_reader(True)

    def replay_reader(self, automatic):
        from dcatpfi_tools import service_ep_scale as ep
        from fault_injection.b3.service_composite import CompositeSession
        from fault_injection.b3.service_scale_plan import RestartScales
        from fault_injection.b3.service_scale_restart import LinearScaleRestart
        f, group = self.case.fixture, self.case.group
        ctrl, ctx = f.controller()
        tx = ctrl.column_commit
        name, op = fixture.SCALE_NAME, tx.group.operation
        file = ctrl.gate.root / 'permit.json'
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_TRIAL_FILE=str(file)))
        self.addCleanup(lambda: file.chmod(0o600) if file.exists() else None)
        grant = fixture.joint_grant(file, group)
        policies = [RestartScales(LinearScaleRestart(q,r,row,policy=fixture.POLICY), ctx, op, grant, group, observe_cpu=automatic)
                    for (q,r), row in zip(f.pairs, f.rows, strict=True)]
        sessions = [CompositeSession(p.plan(), p.linear.linear.runner) for p in policies]
        prepared = [s.step('drained', ctx.stamp(), name, operation=op)['branches']['linear']
                    for s in sessions]
        votes = [p.vote(prepared,fixture.as_group(tx.group)) for p in policies]
        tx.prepare(votes)
        routed = [p.commit_owner(votes) for p in policies]
        tx.wrote(routed)
        entries = []
        for p, s in zip(policies,sessions,strict=True):
            p.accept(routed)
            stack = self.enterContext(ExitStack())
            for attr in (ep.GMM,'npu_moe_token_unpermute'):
                stack.enter_context(patch.object(self.ops,attr,getattr(self.ops,attr,None),create=True))
            if automatic:
                # Separate the four simulated modules, as in independent worker processes.
                stack.enter_context(patch.object(self.ops, 'npu_quant_matmul', self.qmm))
                stack.enter_context(patch.object(self.ops, 'npu_dynamic_quant', quant))
            trial = fixture.Replay(p.resident.reader,stack)
            trial.hidden = next(iter(p.resident.reader.sites.values())).hidden
            torch.npu.current_stream = lambda: NS(npu_stream=7)
            branches = s.step('applied',ctx.stamp(),name,operation=op)['branches']
            entries.append((stack,trial,branches))
        tx.attached([row['expert'] for _,_,row in entries])
        results = []
        off = replace(ctx,action='disable')
        # The serial CPU workers share one torch_npu fixture. Restore each
        # worker's operators before re-entering its predecessor's environment.
        for p,s,(stack,trial,_) in reversed(list(zip(policies,sessions,entries,strict=True))):
            arm = p.reader if automatic else make_scale_session(p.linear, key=p.key, operation=op)
            runner, scheduler = self.prepare_forward(arm,trial,attached=automatic)
            c = p.resident.reader
            if not automatic:
                with patch.object(c,'decision',None), self.assertRaisesRegex(ValueError,'READER_ROUTED'):
                    arm.attach()
                arm.attach()
            try:
                runner.execute_model(scheduler, dummy_run=bool(trial.engine))
                self.assertIsNone(c.session.first_failure)
                self.assertEqual(trial.calls,['W13','W2','merge']*len(c.sites))
                results.insert(0, c.session.report())
            finally:
                if not automatic:
                    arm.detach()
            if automatic:
                seen = s.status()['branches']['linear']['reader']
                self.assertFalse(seen['detached_verified'])
                p.stopping(off,'off')
                s.step('drained',off.stamp(),name,operation='off')
                stop = s.step('applied',off.stamp(),name,operation='off')
                receipt = stop['linear_reader']
                self.assertTrue(receipt['detached_verified'] and stop['restart_required'] and s.isolated)
                self.assertFalse(arm.pins or stop['restored'] or stop['release_allowed'])
                self.assertEqual(seen['cpu_qmm'], receipt['cpu_qmm'])
                from fault_injection.b3.service_scale_reader import verify_retired
                final = stop['branches']['linear']
                def verify(report):
                    return verify_retired(report, final, identity=p.linear.linear.identity)
                self.assertEqual(verify(receipt)['observed'], 0 if trial.engine else len(arm.dispatch.modules))
                with self.assertRaisesRegex(ValueError, 'SCALE_READER_STOP_IDENTITY'):
                    verify(dict(receipt,boot='other'))
                if receipt['cpu_qmm']:
                    fake = json.loads(json.dumps(receipt, allow_nan=False))
                    next(iter(fake['cpu_qmm'].values()))['sha256'] = '0'*64
                    with self.assertRaisesRegex(ValueError, 'SCALE_READER_STOP_OPERAND'):
                        verify(fake)
            else:
                receipt = arm.verify_detached()
            self.assertEqual(receipt['readers'],0 if trial.engine else len(arm.dispatch.modules))
            self.assertEqual(receipt['replica_axis']['dummy'],trial.engine)
            self.assertFalse(receipt['device_consumption_proven'] or receipt['release_allowed'])
            if not automatic:
                p.stopping(off,'off')
                s.step('drained',off.stamp(),name,operation='off')
                s.step('applied',off.stamp(),name,operation='off')
            self.assertEqual(p.linear.phase,'stopped')
            self.assertEqual(p.resident.phase,'restart_pending')
            stack.close()
        joined = tx.group.reconcile_columns(routed, json.loads(json.dumps(results,allow_nan=False)))
        self.assertGreater(joined['remote_to_idle'],0)
        for role in ('w13','w2'):
            self.assertEqual(sum(joined['operand_pairs'][role].values()),joined['layer_pairs'])
        self.assertFalse(joined['qualification_granted'] or joined['recovery_proven'])

    def test_replica_rechecks_entry_and_drained_codes(self):
        session = self.session()
        with patch.object(self.ops, 'npu_quant_matmul', lambda *a, **k: None):
            with self.assertRaisesRegex(ValueError, 'ENTRY'):
                session.attach()
        self.assertFalse(session.pins)
        session.attach()
        with patch.object(session, 'pins', session.pins[:-1]):
            with self.assertRaisesRegex(ValueError, 'HOOKS'):
                session.detach()
        session.detach()
        next(iter(session.dispatch.modules.values())).weight.data.zero_()
        with self.assertRaisesRegex(ValueError, 'READBACK'):
            session.verify_detached()
        self.assertEqual(self.work.phase, 'uncertain')
        self.assertFalse(session.report()['detached_verified'])

    def test_physical_records_are_complete_unpacked_and_constant(self):
        # Exercise the metadata predicates only. No mock NPU or device claim.
        def record(t, fmt):
            return dict(bytes_of(t), format=fmt, backing_bytes=t.untyped_storage().nbytes(),
                        storage_units=t.numel(), element_bytes=t.element_size(), packed_nz_int32=False)
        weight = torch.zeros((8,16), dtype=torch.int8)
        scale = torch.full((16,), 0.25, dtype=torch.bfloat16)
        derived = scale.float()
        bound = {'a': (None, NS(pointers=(('weight',weight,None),
                     ('weight_scale',scale,None), ('weight_scale_fp32',derived,None))))}
        readback = dict(codes={'a.weight':record(weight,29)}, scales={
            'a.weight_scale':record(scale,2), 'a.weight_scale_fp32':record(derived,2)})
        self.assertEqual(_device_targets(bound, readback),
                         {'a.weight_scale':0.25,'a.weight_scale_fp32':0.25})
        for edit in (dict(format=2), dict(packed_nz_int32=True), dict(storage_units=127),
                     dict(backing_bytes=129), dict(nbytes=127), dict(element_bytes=True)):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, 'EXTENT'):
                _physical(dict(readback['codes']['a.weight'], **edit), weight, 29)
        with self.assertRaisesRegex(ValueError, 'EXTENT'):
            _physical(record(weight[1:],29), weight[1:], 29)
        derived.fill_(0.125)
        readback['scales']['a.weight_scale_fp32'] = record(derived,2)
        with self.assertRaisesRegex(ValueError, 'DERIVATIVE'):
            _device_targets(bound,readback)
        derived[1] = 0.25
        readback['scales']['a.weight_scale_fp32'] = record(derived,2)
        with self.assertRaisesRegex(ValueError, 'CONSTANT'):
            _device_targets(bound,readback)
