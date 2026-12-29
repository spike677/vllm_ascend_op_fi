"""CPU rehearsal of row 20 through a single prebound Runner and the W4 AllGather path.

Only the existing CPU producers/terminal kernels are given distinguishable
values. The two installed adapters own their hooks, slot selection and undo.
This is not a controller grant, an NPU run or evidence for a fused QSA path.
"""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

import test_combined_session as rig
from fault_injection.b3.service_combined_session import CombinedSession


NAME, = rig.ep.EP_PREVIOUS


class Operand:
    def __init__(self, codes, scales, pairs):
        self.codes, self.scales = codes, scales
        self.before, self.scale_before = codes.clone(), scales.clone()
        self.expected = codes.clone()
        for dest, source in pairs:
            self.expected[dest] = self.before[source]
        self.calls = []

    def read(self, codes, scales):
        self.calls.append((len(codes), codes.data_ptr() == self.codes.data_ptr(),
                           scales.data_ptr() == self.scales.data_ptr(),
                           torch.equal(codes, self.expected[:len(codes)]),
                           torch.equal(scales, self.scale_before[:len(codes)])))

    def verify(self, test, lengths, *, active=True):
        test.assertEqual(self.calls, [(n, True, True, True, True) for n in lengths])
        test.assertEqual(not torch.equal(self.expected, self.before), active)
        test.assertTrue(torch.equal(self.codes, self.before))
        test.assertTrue(torch.equal(self.scales, self.scale_before))


class PreviousReplay(rig.stack.Replay):
    """Reference from each dispatch's own inverse map, independent of the adapter."""
    fail_down = False

    def dispatch(self, token_dispatch_input):
        pkt = token_dispatch_input
        d = super().dispatch(pkt)
        ids = pkt.topk_ids
        inverse = d.combine_metadata.expanded_row_idx.abs().view_as(ids)
        # The fixture has one two-token request, one singleton and a dummy
        # engine. The first request reverses TopK order between its rows.
        pairs = []
        for slot, expert in enumerate(ids[1].tolist()):
            if pkt.routing.expert_map[expert] >= 0:
                old = ids[0].tolist().index(expert)
                assert old != slot
                pairs.append((int(inverse[1, slot]), int(inverse[0, old])))
        assert len(pairs) == 2
        self.pairs = pairs
        self.w13 = self.sample(d.hidden_states, d.dynamic_scale)
        return d

    def sample(self, q, s):
        q[:, 0] = torch.arange(1, len(q) + 1, dtype=q.dtype)
        s.copy_(torch.arange(1, len(s) + 1, dtype=s.dtype))
        op = Operand(q, s, self.pairs)
        self.producers.append(op)
        return op

    def first(self, **kw):
        self.w13.read(kw['x'], kw['x_scale'])
        q, s = super().first(**kw)
        self.w2 = self.sample(q, s)
        return q, s

    def second(self, **kw):
        q, = kw['x']
        self.w2.read(q, kw['per_token_scale'][0])
        q.zero_()  # the terminal reader may reuse the entire packet
        if self.fail_down:
            raise RuntimeError('DOWN_READER_FAILED')
        return super().second(**kw)


def linear_trace(ops, idle):
    calls = []
    produce, consume = ops.npu_dynamic_quant, ops.npu_quant_matmul

    def quant(x, *, dst_type):
        q, s = produce(x, dst_type=dst_type)
        calls.append(Operand(q, s, [] if idle else [(1, 0)]))
        return q, s

    def matmul(q, *args, **kw):
        calls[-1].read(q, kw['pertoken_scale'])
        return consume(q, *args, **kw)

    ops.npu_dynamic_quant, ops.npu_quant_matmul = quant, matmul
    return calls


def source(*args, **kw):
    x = torch.ones(*args, **kw)
    x[:, 1] = torch.tensor([4, 53, 94, 73])
    return x


def forward(worker, idle):
    # Only change the fixture's source. Leave quantization and its two
    # reader wrappers installed, including the shorter indexer prefix.
    with patch.object(rig, 'torch', NS(ones=source, bfloat16=torch.bfloat16)):
        if idle:
            batch = NS(length=1, total_num_scheduled_tokens=1, num_scheduled_tokens={'idle': 1})
            worker.runner.execute_model(batch, dummy_run=True)
        else:
            worker.runner.execute_model(worker.schedule)


def rehearsal(worker):
    q, e = worker.q.target.inventory, worker.e.target.inventory
    qsa = rig.qsa.ProducerBinding(worker.runner, q.targets[NAME], q.ops)
    expert = rig.ep.GroupedBinding(worker.runner, e.targets[NAME], q.ops)
    return CombinedSession(qsa, expert)


class PreviousComposite(unittest.TestCase):
    def replay(self, engine, local, *, fail_down=False):
        w = rig.Combined()
        try:
            with patch.object(rig.stack, 'Replay', PreviousReplay):
                w.build(engine, local, declared=True)
            w.fixture.producers = []
            w.fixture.fail_down = fail_down
            q, e = w.q.target.inventory, w.e.target.inventory
            with patch.object(rig.scope, 'installed', side_effect=rig.release):
                site = rig.scope.capture(q, e, NAME)
            calls = linear_trace(q.ops, bool(engine))
            session = rehearsal(w)
            self.assertEqual(session.plan.policy.method, 'restore_borrowed_codes')
            w.hold['key'][3] = NAME
            session.step('drained', w.stamp, NAME, operation='op')
            session.step('applied', w.stamp, NAME, operation='op')
            if fail_down:
                with self.assertRaisesRegex(RuntimeError, 'DOWN_READER_FAILED'):
                    forward(w, engine)
                # Returning bytes is necessary but a failed physical reader
                # may still have work pending. Never infer an online clean.
                for op in w.fixture.producers:
                    op.verify(self, (len(op.codes),))
                self.assertTrue(session.snapshot()['expert']['recovery_required'])
                self.assertFalse(session.matches())
                with self.assertRaisesRegex(ValueError, 'COMBINED_BINDING'):
                    session.step('drained', w.off, NAME, operation='off')
                with self.assertRaisesRegex(ValueError, 'EP_UNVERIFIED_INPUT'):
                    session.step('rolled_back', w.stamp, NAME, operation='op')
                self.assertTrue(session.isolated)
                self.assertTrue(session.recovery['qsa']['idle_audit'])
                self.assertEqual(w.runner.execute_model, w.base)
                return
            try:
                forward(w, engine)
                state = session.status()
            finally:
                session.step('drained', w.off, NAME, operation='off')
                stop = session.step('applied', w.off, NAME, operation='off')
            self.assertTrue(stop['idle_audit'] and stop['restored'] and stop['bytes_verified'])
            self.assertEqual(w.runner.execute_model, w.base)
            for label, report in state['branches'].items():
                self.assertIsNone(report['first_failure'], label)
                self.assertEqual(report, stop['branches'][label]['final'])
            self.assertEqual(len(calls), len(q.targets[NAME].facts['dispatch']['readers']))
            for call in calls:
                call.verify(self, (4, 3), active=not engine)
            self.assertEqual(len(w.fixture.producers), 2 * len(e.layers))
            for op in w.fixture.producers:
                op.verify(self, (len(op.codes),))
            return q.identity, site, state
        finally:
            w.doCleanups()

    def test_failed_down_read_keeps_composite_isolated_after_byte_restore(self):
        self.replay(0, 0, fail_down=True)

    def test_joint_prefix_and_remote_to_idle_in_one_runner_call(self):
        workers = [self.replay(engine, local) for engine in range(2) for local in range(2)]
        identities, sites, states = map(list, zip(*workers, strict=True))
        group = identities[0]['replica']
        census = dict(api_count=1, apis=[0], phase='startup', lb='internal', run=group['run'],
                      width=len(group['tp']), ep=group['ep'],
                      tp={x['replica']['engine']: x['tp'] for x in identities},
                      boots={x['rank']: x['boot'] for x in identities})
        owners = rig.Owners.bind(census, identities)
        with patch.object(rig.scope, 'installed', side_effect=rig.release):
            proof = rig.scope.preflight(sites, owners, identities, NAME)
        self.assertEqual(proof['recovery'], 'restore_borrowed_codes')
        self.assertFalse(proof['executable'] or proof['qualification_granted'])
        self.assertEqual(proof['missing'], [])
        layout = owners.expert_placement([s['expert'] for s in sites])
        reader = sites[0]['expert']['dispatch']
        epoch = rig.fingerprint([states[0]['key'], 'op', layout.identity])
        reports = [state['branches']['expert'] for state in states]
        joined = rig.stack.stack_call.stack_packets(reports, layout, owners.members, owners=owners,
                name=NAME, paths=reader['paths'], k=reader['k'], epoch=epoch,
                mode='previous', columns=rig.GatherColumns(owners, identities))
        for state, identity, report in zip(states, identities, joined, strict=True):
            self.assertEqual((state['rank'], state['boot']), (identity['rank'], identity['boot']))
            self.assertEqual(state['key'], states[0]['key'])
            self.assertEqual(state['operation'], 'op')
            self.assertEqual(report['attempts']['hits'], len(reader['paths']))
            self.assertEqual(report['adjacent'], 2 * len(reader['paths']))
            self.assertGreater(report['active_pairs'], report['adjacent'])
            layers = rig.decode_layers(report, identity['rank'], reader['paths'])
            for records in layers:
                record, = records
                self.assertEqual([v['role'] for v in record['reads']], ['w13', 'w2'])
                for read in record['reads']:
                    self.assertTrue(read['source_intact'])
                    self.assertEqual((read['eligible'], read['changed'], read['restored']), (2, 2, 2))
                self.assertGreater(record['reads'][1]['restored_packet_bytes'], 0)
            qsa = state['branches']['qsa']
            if identity['replica']['engine']:
                self.assertEqual(qsa['readers'], 0)
                self.assertEqual(report['remote_to_idle'], report['active_pairs'])
            else:
                events = qsa['events']
                for field in ('eligible_pairs', 'borrowed_rows', 'restored_rows', 'intact_pairs'):
                    self.assertEqual(events[field], 2 * len(proof['scope']['qsa']))
                axis, = qsa['replica_axis']['steps']
                for field in ('requests', 'counts', 'slots'):
                    self.assertEqual(axis[field], layers[0][0]['frame'][field])
