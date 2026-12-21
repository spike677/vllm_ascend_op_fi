"""Q4 row 2 CPU argument checks. No NPU or recovery qualification."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_scale_reader as replay
from dcatpfi_tools.service_combined import ScalePair
from fault_injection.b3.service_persistent_spec import WEIGHT_NAME, persistent_spec
from fault_injection.b3.service_reload_evidence import bytes_of
from fault_injection.b3.service_scale_reader import (
    LinearScaleReader, _device_targets, make_scale_session, verify_retired)
from fault_injection.b3.service_scale_restart import LinearScaleRestart


class JointWeightReader(unittest.TestCase):
    qmm = replay.ScaleReaders.qmm
    prepare_forward = replay.ScaleReaders.prepare_forward
    packet = replay.ScaleReaders.packet

    def setUp(self):
        self.enterContext(patch.object(replay.manifest.Scheme, '__init__',
                                       lambda obj: setattr(obj, 'quant_method', replay.DynamicCPU())))
        base = self.case = replay.fixture.ScaleRestart()
        self.addCleanup(base.doCleanups)
        base.setUp()
        self.ops = base.fixture.ops
        self.ops.npu_dynamic_quant = replay.quant
        self.ops.npu_quant_matmul = self.qmm
        self.calls = []
        pairs = [ScalePair.bind(q, r.report, name=WEIGHT_NAME) for q, r in base.fixture.pairs]
        rows = [pair.receipt() for pair in pairs]
        base.fixture.pairs = [(p.linear, p.resident) for p in pairs]
        base.fixture.rows = base.group['rows'] = rows
        self.group = base.group
        self.epoch = dict(key=[*base.key[:3], WEIGHT_NAME], operation='code-on')
        self.work = [LinearScaleRestart(pair.linear, pair.resident, row, policy=replay.fixture.POLICY)
                     for pair, row in zip(pairs, rows, strict=True)]

    def prepare(self):
        return json.loads(json.dumps([w.prepare(**self.epoch) for w in self.work]))

    def test_routed_key_and_idle_linear_side_use_the_same_worker_cycle(self):
        # The old CPU driver names its controller ballot and composite step
        # separately. Only change these fixture inputs, never a product name.
        spec = persistent_spec(WEIGHT_NAME)
        self.assertNotEqual(spec.name, spec.routed_name)
        with patch.object(replay.fixture.fixture, 'NAME', spec.routed_name), \
             patch.object(replay.fixture, 'SCALE_NAME', spec.name):
            replay.ScaleReaders.replay_reader(self, automatic=True)

    def test_saturated_codes_are_read_without_claiming_a_changed_operand(self):
        self.enterContext(patch.object(torch, 'npu', NS(current_stream=lambda: NS(npu_stream=7)),
                                       create=True))
        for w in self.work:
            for pin in w.linear.cache.pins.values():
                if pin.role in ('qkv', 'qsa_index'):
                    pin.methods[0].weight.data.fill_(127)
        work = self.work[0]
        work.install(self.prepare(), **self.group)
        session = make_scale_session(work, **self.epoch)
        runner, schedule = self.prepare_forward(session)
        session.attach()
        try:
            runner.execute_model(schedule)
        finally:
            session.detach()
        proof = session.verify_detached()
        stopped = work.stop(key=work.key, operation='code-off')
        status = verify_retired(proof, stopped, identity=session.dispatch.identity)
        self.assertEqual(status['observed'], len(session.dispatch.modules))
        self.assertGreater(status['calls'], 0)
        self.assertEqual(status['changed_operands'], 0)
        self.assertTrue(all(r['changed'] is False for r in proof['cpu_qmm'].values()))

    def test_qmm_receives_w8_target_not_original_and_unchanged_channel_scales(self):
        self.enterContext(patch.object(torch, 'npu', NS(current_stream=lambda: NS(npu_stream=7)),
                                       create=True))
        prepared = self.prepare()
        for i, work in enumerate(self.work):
            with self.subTest(rank=work.receipt['rank']):
                work.install(prepared, **self.group)
                session = make_scale_session(work, **self.epoch)
                reader = session.dispatch
                runner, schedule = self.prepare_forward(session)
                self.calls.clear()
                session.attach()
                try:
                    runner.execute_model(schedule)
                finally:
                    session.detach()
                proof = json.loads(json.dumps(session.verify_detached()))
                stopped = work.stop(key=work.key, operation='code-off')
                status = verify_retired(proof, stopped, identity=reader.identity)
                self.assertFalse(status['device'] or proof['device_consumption_proven']
                                 or proof['kernel_call_proven'] or proof['release_allowed'])
                self.assertEqual(status['changed_operands'], len(reader.modules))
                self.assertEqual(len(self.calls), len(reader.modules))
                for x2, scale, scale_record, output in self.calls:
                    path, = (p for p, m in reader.modules.items() if m.weight is x2)
                    field = path + '.weight'
                    self.assertIs(scale, reader.modules[path].weight_scale)
                    self.assertEqual(scale_record, prepared[i]['proposal']['codes'][path + '.weight_scale'])
                    measured = bytes_of(x2)
                    self.assertEqual(measured, prepared[i]['proposal']['target'][field])
                    self.assertNotEqual(measured, prepared[i]['proposal']['before'][field])
                    self.assertEqual(proof['cpu_qmm'][field], dict(calls=1, valid=3,
                        physical=4 if path in reader.shared else 3, sha256=measured['sha256'],
                        scale_sha256=scale_record['sha256'], changed=True))
                    torch.testing.assert_close(output[:3], torch.ones((3, 8)) @ x2.float() * scale.float())
                for key, value in (('sha256', '0'*64), ('scale_sha256', '0'*64), ('changed', False)):
                    forged = deepcopy(proof)
                    next(iter(forged['cpu_qmm'].values()))[key] = value
                    with self.assertRaisesRegex(ValueError, 'STOP_OPERAND'):
                        verify_retired(forged, stopped, identity=reader.identity)

    def test_different_operand_or_generation_does_not_call_qmm(self):
        work = self.work[0]
        work.install(self.prepare(), **self.group)
        with self.assertRaisesRegex(ValueError, 'ACTIVATION'):
            LinearScaleReader(work, key=persistent_spec(WEIGHT_NAME).routed_key(work.key),
                              operation=self.epoch['operation'])
        for field in ('x2', 'scale'):
            reader = LinearScaleReader(work, **self.epoch)
            module, kwargs = self.packet(reader)
            kwargs[field] = kwargs[field].clone()
            with self.assertRaisesRegex(ValueError, 'WEIGHTS'):
                reader.consume(module, 7, self.ops.npu_quant_matmul, **kwargs)
            self.assertFalse(reader.report()['cpu_qmm'])
        reader = LinearScaleReader(work, **self.epoch)
        module, kwargs = self.packet(reader)
        module.weight_scale_fp32.data.zero_()
        with self.assertRaisesRegex(ValueError, 'DRIFT_weight_scale_fp32'):
            reader.consume(module, 7, self.ops.npu_quant_matmul, **kwargs)
        with self.assertRaisesRegex(ValueError, 'READBACK'):
            work.verify()
        self.assertFalse(self.calls)

    def test_weight_metadata_does_not_require_a_constant_scale(self):
        # Exercise only the extent predicate with CPU data and example NPU metadata.
        weight = torch.full((8, 4), 127, dtype=torch.int8)
        scale = torch.arange(1, 5, dtype=torch.bfloat16)
        fields = (('weight', weight, None), ('weight_scale', scale, None),
                  ('weight_scale_fp32', scale.float(), None))
        bound = {'a': (None, NS(pointers=fields))}
        readback = dict(codes={}, scales={})
        for key, tensor, _ in fields:
            code = key == 'weight'
            readback['codes' if code else 'scales']['a.' + key] = dict(
                bytes_of(tensor), format=29 if code else 2, backing_bytes=tensor.untyped_storage().nbytes(),
                storage_units=tensor.numel(), element_bytes=tensor.element_size(), packed_nz_int32=False)
        self.assertEqual(_device_targets(bound, readback, weight=True), {})
        with self.assertRaisesRegex(ValueError, 'CONSTANT'):
            _device_targets(bound, readback)
        readback['codes']['a.weight']['format'] = 2
        with self.assertRaisesRegex(ValueError, 'EXTENT'):
            _device_targets(bound, readback, weight=True)
