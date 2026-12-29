"""CPU adapter integration. No product registration, online permit or field qualification."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_worker, service_text_replica
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_combined_session import CombinedSession
from fault_injection.b3.service_composite import CompositeSession
from fault_injection.b3.service_expert_binding import GroupedBinding
from fault_injection.b3.service_expert_join import GatherColumns
from fault_injection.b3.service_qsa_replicas import ProducerBinding
from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_text_plan import text_plan
from dcatpfi_tools.service_ep_stack_call import stack_packets

import test_combined_session as projection
import test_projection_producer_session as cpu
import test_text_replica as text


REENCODE = 'b3.row11.activation_requant'
NORMALIZE = 'b3.row18.norm_output'


def _projection_session(worker):
    # Only reuse the fixture's live objects, never its row-9 ticket or role selection.
    q, e = (b.target.inventory for b in (worker.q, worker.e))
    return CombinedSession(ProducerBinding(worker.runner, q.targets[REENCODE], q.ops),
                           GroupedBinding(worker.runner, e.targets[REENCODE], e.ops))


class Extensibility(unittest.TestCase):
    def _check_qmm(self, worker, expected_reads):
        # Capture the CPU backend below the installed wrappers. Row 11 changes
        # codes while retaining scale, even with a shorter second reader.
        dq, qmm = cpu.dq, cpu.qmm
        originals, extents = [], []
        n = worker.schedule.length

        def produced(x):
            pair = dq(x)
            originals.append(tuple(t.clone() for t in pair))
            return pair

        def read(x1, x2, scale, *, pertoken_scale):
            codes, factors = originals[-1]
            extents.append(len(x1))
            self.assertTrue(torch.equal(factors[:len(x1)], pertoken_scale))
            self.assertTrue((codes[:n] != x1[:n]).any(dim=1).all().item())
            self.assertTrue(torch.equal(codes[n:len(x1)], x1[n:]))
            return qmm(x1, x2, scale, pertoken_scale=pertoken_scale)

        with patch.object(cpu, 'dq', produced), patch.object(cpu, 'qmm', read):
            worker.runner.execute_model(worker.schedule)
        self.assertEqual(len(originals) * 2, expected_reads)
        self.assertEqual(extents, [n + 1, n] * len(originals))

    def _reencode(self, engine, local):
        worker = projection.Combined()
        try:
            worker.build(engine, local, declared=True)
            worker.hold['key'][-1] = REENCODE
            obj = _projection_session(worker)
            q, e = obj.branches.values()
            # The split fixture has two QMM operands per layer. Four main and
            # two index dependency edges describe later users, not extra QMMs.
            roles = {'qkv': ('q_norm','k_norm','value','qsa'),
                     'qsa_index': ('token_key','block_selection')}
            expected = {(role,i) for role,i in worker.linear.cache.logical if role in roles}
            branch, = (s for s in obj.plan.branches if s.label=='qsa')
            self.assertEqual(set(branch.readers), {(role,i,user) for role,i in expected for user in roles[role]})
            self.assertEqual(len(branch.writers),len(expected))
            self.assertNotEqual(q.target.scope.ticket, worker.q.target.scope.ticket)
            self.assertNotEqual(e.target.scope.ticket, worker.e.target.scope.ticket)
            before = obj.step('drained', worker.stamp, REENCODE, operation='op')['branches']
            obj.step('applied', worker.stamp, REENCODE, operation='op')
            try:
                self.assertIs(q.live.spec, service_worker.RECIPES[REENCODE])
                self.assertIs(e.live.spec, q.live.spec)
                self.assertEqual(q.live.spec.mode, 'requant')
                if engine:
                    idle = NS(length=1, total_num_scheduled_tokens=1, num_scheduled_tokens={'idle': 1})
                    worker.runner.execute_model(idle, dummy_run=True)
                else:
                    self._check_qmm(worker, len(expected))
                status = obj.status()
                self.assertEqual(status['key'], worker.hold['key'])
                reports = status['branches']
                self.assertFalse(any(r['first_failure'] for r in reports.values()))
                linear, expert = reports['qsa'], reports['expert']
                self.assertTrue(expert['pending_join'])
                if engine:
                    self.assertEqual(linear['readers'], 0)
                    self.assertTrue(all(r['remote_to_idle'] > 0 for r in expert['stream']))
                else:
                    self.assertEqual(linear['attempts']['hits'], len(expected))
                    self.assertEqual(linear['readers'], len(expected))
                    self.assertEqual(linear['events']['closed_producers'] * 2, linear['readers'])
                    self.assertTrue(all(n == worker.schedule.length for n in linear['changed_rows'].values()))
                self.assertEqual(worker.fixture.calls, ['W13', 'W2', 'merge'] * len(worker.fixture.layers))
            finally:
                obj.step('drained', worker.off, REENCODE, operation='off')
                end = obj.step('applied', worker.off, REENCODE, operation='off')
            self.assertTrue(obj.audit()['idle_audit'])
            for label, last in end['branches'].items():
                self.assertEqual(last['final'], reports[label])
                self.assertEqual(last['operands'], before[label]['unmodified'])
            return q.target.inventory.identity, e.target.facts, status
        finally:
            worker.doCleanups()

    def test_reencode_two_producers_grouped_return(self):
        ids, sites, states = zip(*(self._reencode(dp, tp) for dp in range(2) for tp in range(2)))
        census = dict(api_count=1, apis=[0], phase='startup', lb='internal',
                      width=len(ids[0]['tp']), ep=ids[0]['ep'], run=ids[0]['replica']['run'],
                      tp={x['replica']['engine']: x['tp'] for x in ids},
                      boots={x['rank']: x['boot'] for x in ids})
        owners = Owners.bind(census, ids)
        layout = owners.expert_placement(sites)
        dispatch = sites[0]['dispatch']
        epoch = fingerprint([states[0]['key'], states[0]['operation'], layout.identity])
        reports = [s['branches']['expert'] for s in states]
        def join(rows):
            return stack_packets(rows, layout, owners.members, owners=owners, name=REENCODE,
                                 paths=dispatch['paths'], k=dispatch['k'], epoch=epoch,
                                 mode=CONTRACTS[REENCODE].mode, columns=GatherColumns(owners, ids))
        for row in join(reports):
            self.assertGreater(row['attempts']['hits'], 0)
            self.assertEqual(set(row['column_returns']), set(dispatch['paths']))
            self.assertTrue(all(x['sampled']['tp_sum_words'] for x in row['column_returns'].values()))
        # Fused W2 receives a packet. Its inaccessible floating input is not a changed producer.
        self.assertTrue(dispatch['opaque_activation_layers'])
        with self.assertRaises(ValueError):
            join(reports[:-1])

    def _norm(self):
        case = text.Replica()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.grant(NORMALIZE)
        self.norm_boots = case.boots
        inv = case.inv[0]
        record, target, adapter = inv.resolve(NORMALIZE, case.boots)
        self.assertIs(adapter, service_text_replica.ReplicaText)
        b = service_worker.Binding(inv.runner, target, adapter, inv, role=CONTRACTS[NORMALIZE].role)
        b.site = record['site']
        plan = text_plan(NORMALIZE, b)
        stamp = dict(service=case.owners.service, owner='dcat-'+'a'*32, generation=1, action='enable')
        return CompositeSession(plan, inv.runner), stamp

    def test_norm_reader_padding_and_unrelated_use(self):
        obj, stamp = self._norm()
        runner = obj.runner
        runner.execute_model(text.batch())
        baseline = runner.owner.rotary_emb.received.clone()
        obj.step('drained', stamp, NORMALIZE, operation='op')
        obj.step('applied', stamp, NORMALIZE, operation='op')
        try:
            runner.execute_model(text.batch())
            report = obj.status()['branches']['norm']
            self.assertEqual((report['reader'],), obj.plan.branches[0].readers)
            self.assertEqual((report['readers'], report['padding'], report['attempts']['hits']), (1, 1, 1))
            seen = runner.owner.rotary_emb.received
            self.assertTrue(torch.equal(runner.unrelated.flatten(1), baseline))
            self.assertTrue(torch.equal(seen[:-1], baseline[:-1] * CONTRACTS[NORMALIZE].gain))
            self.assertTrue(torch.equal(seen[-1], baseline[-1]))
        finally:
            stop = dict(stamp, action='disable')
            obj.step('drained', stop, NORMALIZE, operation='off')
            result = obj.step('applied', stop, NORMALIZE, operation='off')
        self.assertEqual(result['final'], report)
        self.assertTrue(obj.audit()['bytes_verified'])
        runner.execute_model(text.batch())
        self.assertTrue(torch.equal(runner.owner.rotary_emb.received, baseline))

    def test_fused_bypass_is_not_a_consumption(self):
        obj, stamp = self._norm()
        obj.step('drained', stamp, NORMALIZE, operation='op')
        obj.step('applied', stamp, NORMALIZE, operation='op')
        obj.runner.owner.fused = True
        try:
            obj.runner.execute_model(text.batch())
            report = obj.status()['branches']['norm']
            self.assertEqual(report['first_failure'], 'TEXT_FUSED_REQUIRES_SEPARATE_CONSUMER')
            self.assertEqual(report['attempts']['hits'], 0)
        finally:
            obj.runner.owner.fused = False
            self.assertTrue(obj.step('rolled_back', stamp, NORMALIZE, operation='op')['restored'])

    def test_norm_cannot_switch_contract_or_boot_between_stages(self):
        obj, stamp = self._norm()
        binding = obj.branches['norm']
        with self.assertRaisesRegex(ValueError, 'TEXT_PLAN_SCOPE'):
            text_plan('b3.row22.position_row_swap', binding)
        other='b3.row30.norm_variance_over'
        # A shared candidate cannot authorize a different command.
        self.assertEqual(text_plan(other,binding).name,other)
        with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_TARGET'):
            binding.ops.resolve(other, self.norm_boots)
        with self.assertRaisesRegex(ValueError, 'COMBINED_OWNER'):
            obj.step('drained',stamp,other,operation='op')
        with patch.dict(binding.ops.records[binding.role][-1]['dispatch'], consumer='different'):
            with self.assertRaisesRegex(ValueError, 'TEXT_PLAN_TARGET'):
                text_plan(NORMALIZE, binding)
        obj.step('drained', stamp, NORMALIZE, operation='op')
        with patch.dict(binding.ops.identity, boot='other'):
            with self.assertRaisesRegex(ValueError, 'TEXT_BINDING_DRIFT'):
                obj.step('applied', stamp, NORMALIZE, operation='op')
        self.assertIsNone(binding.live)
        self.assertTrue(obj.step('rolled_back', stamp, NORMALIZE, operation='op')['idle_audit'])

    def test_norm_unverified_original_fails_closed(self):
        obj, stamp = self._norm()
        obj.step('drained', stamp, NORMALIZE, operation='op')
        obj.step('applied', stamp, NORMALIZE, operation='op')
        stop = dict(stamp, action='disable')
        obj.step('drained', stop, NORMALIZE, operation='off')
        obj.runner.owner.q_norm.weight.zero_()  # CPU fixture only, simulate an unrelated mutation
        with self.assertRaisesRegex(ValueError, 'D032_BYTES_CHANGED'):
            obj.step('applied', stop, NORMALIZE, operation='off')
        self.assertTrue(obj.isolated)
        with self.assertRaisesRegex(ValueError, 'COMBINED_NOT_IDLE'):
            obj.audit()
