"""R0 controls for the frozen dev179 projection slice. No grant or live service."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools.service_dedicated import require_idle
from fault_injection.b3 import service_qsa_replicas as replicas
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_expert_packets import RoutedBatch
from fault_injection.b3.service_projection_events import Edge, ProductionStep
from fault_injection.b3.service_worker import RECIPES
from test_projection_events import dq, qmm
import test_qsa_replicas as fixture
from test_snapshot_ownership import group


NAME = 'b3.row9.quant_saturation'


class Saturation(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[127., -1., 2.5/256], [-127., 1., 3.5/256], [1., -13., 127.]])
        self.raw = dq(self.x)
        self.expected = torch.tensor([[127, -128, 2], [-128, 127, 4], [1, -13, 127]], dtype=torch.int8)
        self.scale = torch.tensor([1/256, 1/256, 1.])
        self.spans = (Span('only-request', 0, 2),)
        self.spec = RECIPES[NAME]
        self.layers = {p:NS(weight=torch.ones((3, 2), dtype=torch.int8),
                            weight_scale=torch.ones(2, dtype=torch.bfloat16)) for p in ('main', 'index')}

    def production(self):
        step = ProductionStep(self.spec, self.layers)
        edges = [Edge('main', self.layers['main'], 3), Edge('index', self.layers['index'], 2)]
        return step, step.produce(self.x, self.raw, self.spans, edges, 1)

    def read(self, step, pair, path):
        count = 2 if path == 'index' else 3
        layer = self.layers[path]
        return step.consume(path, 1, qmm, pair[0][:count], layer.weight, layer.weight_scale,
                            pertoken_scale=pair[1][:count])

    def test_shared_prefix_one_producer_two_actual_cpu_reads_untouched_padding(self):
        step, (codes, scales) = self.production()
        self.assertTrue(torch.equal(codes, self.expected))
        self.assertTrue(torch.equal(scales, self.scale))
        for path in self.layers:
            result = self.read(step, (codes, scales), path)
            expected = self.expected.float().sum(1) * self.scale
            self.assertTrue(torch.equal(result[:, 0], expected[:len(result)]))
        report = step.finish()
        self.assertEqual((report['events']['producers'], report['events']['readers']), (1, 2))
        for a, b in zip(self.raw, dq(self.x)):
            self.assertTrue(torch.equal(a, b))

    def test_foreign_or_missing_reader_never_closes(self):
        step, pair = self.production()
        self.read(step, pair, 'main')
        with self.assertRaisesRegex(ValueError, 'READER_PAIR'):
            self.read(step, (pair[0].clone(), pair[1]), 'index')
        step, pair = self.production()
        self.read(step, pair, 'main')
        with self.assertRaisesRegex(ValueError, 'UNCONSUMED'):
            step.finish()
        step, pair = self.production()
        with self.assertRaisesRegex(ValueError, 'UNDECLARED_READER'):
            step.outside(pair[0][:1], pair[1][:1])

    def test_storage_alias_or_incompatible_layout(self):
        step, pair = self.production()
        self.layers['index'].weight = self.layers['index'].weight.clone()
        with self.assertRaisesRegex(ValueError, 'WEIGHTS'):
            self.read(step, pair, 'index')
        self.layers['index'].weight = self.layers['main'].weight.view(3, 2)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_STORE'):
            self.production()
        self.layers['index'].weight = torch.ones((2, 3), dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, 'OBJECT_CHANGED'):
            self.production()

    def test_expert_slot_inverse_preserves_nonrouted_rows(self):
        rows = NS(source_rows=2, indices=(0, 1), owners=((1, 0, 8), (0, 0, 9)), total=3)
        order = [1, 0, 2]
        batch = RoutedBatch.from_rows(rows, self.spans, len(self.x))
        routed = tuple(x[order] for x in self.raw)
        (codes, scales), stats = batch.encode(self.spec, self.x, routed, before_dispatch=True)
        self.assertTrue(torch.equal(codes, self.expected[order]))
        self.assertTrue(torch.equal(scales, self.scale[order]))
        self.assertEqual((stats['codes'], stats['scales']), (2, 2))
        rows.indices = (0, 0)
        with self.assertRaisesRegex(ValueError, 'ROUTED_DEST'):
            RoutedBatch.from_rows(rows, self.spans, len(self.x))


class QsaBindings(unittest.TestCase):
    """Use existing CPU substitute Runner/ops, with real admission and binding code."""

    def setUp(self):
        self.rig = fixture.Replicas()
        self.rig.setUp()
        self.addCleanup(self.rig.doCleanups)
        self.owners = self.rig.owners = fixture.Owners.bind(*group(2))
        self.boots = dict(zip(map(str, self.owners.members), self.owners.boots, strict=True))

    def test_four_members_selection_and_source_only_drift_in_dev179(self):
        inventories = [self.rig.make(rank, capacity=32)[1] for rank in self.owners.members]
        ident = [inv.identity for inv in inventories]
        records = [inv.discovery([NAME], self.boots)[NAME] for inv in inventories]
        self.assertTrue(all(r['reason'] == 'ValueError SERVICE_READ_ONLY' for r in records))
        def verify(rows):
            return replicas.verify_sites(rows, self.owners, ident, NAME)
        self.assertTrue(verify(records))
        for broken in (records[:-1], records[::-1], records[:-1] + records[:1]):
            with self.assertRaisesRegex(ValueError, 'QSA_REPLICA_MEMBERS'):
                verify(broken)
        # This is an observed defect of the frozen version, not a future safety rule.
        changed = deepcopy(records)
        last = changed[-1]
        last['dispatch']['readers'][0]['source'] = 'f' * 64
        witness = replicas.location_identity(ident[-1], last['site'], last['method'], last['ownership'],
            dict(ticket=last['ticket'], dispatch=last['dispatch']))
        self.assertNotEqual(witness, last['witness'])
        with self.assertRaisesRegex(ValueError, 'QSA_REPLICA_SELECTION'):
            verify(changed)

    def test_same_name_cannot_select_experts_or_drop_side_reader_through_qsa(self):
        from fault_injection.b3.service_projection_dispatch import selection
        from test_paired_scope import record
        query = record('q4-dp-queries', 'saturation')
        expert = record('q4-ep-stack', 'saturation')
        self.assertEqual(query['internal'], NAME)
        self.assertEqual(expert['internal'], NAME)
        self.assertEqual(query['operation'], expert['operation'])
        self.assertNotEqual(query['target_filter'], expert['target_filter'])
        for channel in ('dcat', 'registry'):
            self.assertNotEqual(query[channel]['enable'], expert[channel]['enable'])
        rig, inv = self.rig.make(self.owners.members[0], capacity=32)
        args = inv.cache, rig.runner, inv.identity, inv.epoch, NAME
        with self.assertRaisesRegex(ValueError, 'GROUPED_ADAPTER_REQUIRED'):
            selection(*args, **expert['target_filter'])
        with self.assertRaisesRegex(ValueError, 'SHARED_CLOSURE'):
            selection(*args, module_glob='*.self_attn.qkv_proj')

    def test_missing_operator_unwinds_prior_hooks(self):
        rig, inv = self.rig.make(self.owners.members[0], capacity=32)
        session = replicas.Session(rig.runner, inv.targets[NAME], rig.ops, RECIPES[NAME], measure=False)
        execute, prepare, quant = rig.runner.execute_model, rig.runner.prepare_inputs, rig.ops.npu_dynamic_quant
        with patch.object(rig.ops, 'npu_quant_matmul', None):
            with self.assertRaisesRegex(ValueError, 'D032_BUSY'):
                session.attach()
        self.assertFalse(session.pins)
        self.assertIs(rig.runner.execute_model, execute)
        self.assertIs(rig.runner.prepare_inputs, prepare)
        self.assertIs(rig.ops.npu_dynamic_quant, quant)

    def test_bind_consume_disable_restore_and_reject_unproved_recovery(self):
        rig, inv = self.rig.make(self.owners.members[-1], capacity=32, requests=['a','b'])
        sched = NS(length=3, num_scheduled_tokens={'a':2, 'b':1}, total_num_scheduled_tokens=3)
        before = rig.runner.execute_model(sched).clone()
        b = replicas.ProducerBinding(rig.runner, inv.targets[NAME], rig.ops)
        stamp = dict(owner='local', service=self.owners.service, generation=1, action='enable')
        start = b.step('drained', stamp, NAME)
        b.step('applied', stamp, NAME)
        try:
            rig.runner.execute_model(sched)
            status = b.snapshot()
            self.assertEqual(status['readers'], len(rig.layers)*2)
            self.assertEqual(status['replica_axis']['steps'][0]['slots'], [30, 31])
        finally:
            stamp['action'] = 'disable'
            b.step('drained', stamp, NAME)
            off = b.step('applied', stamp, NAME)
        require_idle(off)
        self.assertEqual(start['unmodified'], off['operands'])
        self.assertTrue(torch.equal(before, rig.runner.execute_model(sched)))
        self.assertEqual(b.snapshot(), dict(idle=True, pins=0))
        for failure in (dict(bytes_verified=False), dict(owners=1), dict(restored=False)):
            with self.assertRaisesRegex(ValueError, 'IDLE_AUDIT'):
                require_idle(dict(off, **failure))
