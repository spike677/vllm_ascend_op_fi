"""One CPU runner per member with pinned W8 projections and packed W4 experts."""
import inspect
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_expert_slots as slots
from test_projection_manifest import model_fixture, release
from dcatpfi_tools.service_dedicated import PairedControl, RestartPending
from dcatpfi_tools.service_dedicated_gate import PairGate, save
from dcatpfi_tools.service_ep_commit import ColumnCommit, attached_record
from dcatpfi_tools.service_ep_resident import Resident, POLICY
from dcatpfi_tools.service_replica_target import ExpertWriteGroup
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3 import service_combined_scales as scales, service_qsa_replicas as qsa
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_domain import inspect_owner
from fault_injection.b3.service_snapshot_ownership import Owners


NAME = scales.SCALE_NAME


def readers(runner, main, path, audited):
    a = runner.model.get_submodule(path)
    return NS(owner=a, main=main, index=a.indexer.index_qk_proj, hot=True, reusable=True,
              current=lambda: None)


class ScaleScope(unittest.TestCase):
    def setUp(self):
        # No sockets or startup request. Reuse the stock EP fixture with a
        # narrow hidden axis and compatible small W8 reader dimensions.
        case = slots.ExpertScaleReview()
        case.setUp()
        case.column_env()
        self.addCleanup(case.doCleanups)
        self.ops = sys.modules['torch_npu']
        fmt = self.ops.get_npu_format
        self.ops.get_npu_format = lambda t: 29 if t.dtype == torch.int8 else fmt(t)
        digest, doc = release()
        spec = doc['models']['q4']
        spec['geometry'].update(hidden_size=8, num_attention_heads=2, num_key_value_heads=2,
                                head_dim=1, indexer_n_heads=1, indexer_kv_heads=1, indexer_head_dim=1)

        def model(profile):
            runner, identity, _, _ = model_fixture(profile)
            text = runner.vllm_config.model_config.hf_text_config
            for k, v in spec['geometry'].items():
                setattr(text, k, v)
            for layer in runner.model.language_model.model.layers:
                a = layer.self_attn
                if hasattr(a, 'qkv_proj'):
                    a.attn_output_gate = True
                    main, side = a.qkv_proj, a.indexer.index_qk_proj
                    main.total_num_heads, main.total_num_kv_heads, main.head_size = 4, 2, 1
                    main.output_partition_sizes = [2, 1, 1]
                    side.output_size = 2
                    for m in (main, side):
                        m.weight = torch.ones(8, m.weight_scale.numel(), dtype=torch.int8)
            return runner, identity, digest, spec

        original = slots.column_fixture

        def column(*args):
            runner = original(*args)
            for layer in runner.model.language_model.model.layers:
                layer.mlp.gate.weight = torch.empty(256, 8, device='meta')
            return runner

        self.enterContext(patch.object(slots, 'model_fixture', model))
        self.enterContext(patch.object(slots, 'column_fixture', column))
        self.enterContext(patch.object(scales, 'installed', return_value=(digest, doc)))
        self.enterContext(patch('fault_injection.b3.service_projection_plan.installed', return_value=(digest, doc)))
        self.enterContext(patch.object(qsa.local, 'review_sources', return_value=()))
        self.enterContext(patch.object(qsa.local, 'readers_at', side_effect=readers))
        self.enterContext(patch.object(qsa, 'runner_signature', side_effect=lambda r, **k:
                                      inspect.signature(r.execute_model)))
        tp, ep = {0: [11, 5], 1: [4, 12]}, [5, 4, 12, 11]
        members = tp[0] + tp[1]
        boots = {r: 'boot-' + str(r) for r in members}
        self.census = dict(api_count=1, apis=[0], phase='startup', lb='internal', profile='q4',
                           ep=ep, tp=tp, run='one', width=2, boots=boots, prefix=True)
        self.ids, self.pairs, self.rows = [], [], []
        for index, rank in enumerate(members):
            engine, shard = divmod(index, self.census['width'])
            group = dict(profile='q4', rank=rank, run='one', engine=engine, tp=tp[engine],
                         world=sorted(members), ep=ep, worker_rank=shard, dp=[g[shard] for g in tp.values()])
            identity = dict(profile='q4', rank=rank, tp=tp[engine], ep=ep, boot=boots[rank],
                            plugin=False, measure=False, hardware='cpu', replica=group, versions={},
                            software={'sha256':'cpu'}, eager=True, prefix=True, async_scheduling=True, capacity=32)
            self.ids.append(identity)
            site = dict(rank=rank, sites={})
            view = dict(identity=[identity], sites=[site])
            (cache, runner, _, _), _, _ = slots.owner_fixture(2, view=view, columns=True, sp=False)
            linear = qsa.Inventory(runner, identity, cache, self.ops, names=qsa.SCALES)
            resident = Resident(cache, runner, identity, self.ops, site['projection_inventory'], names=(NAME,))
            self.pairs.append((linear, resident))
            with patch('fault_injection.b3.service_projection_snapshots.SnapshotSet.__init__',
                       side_effect=AssertionError('must not even budget a backup')):
                self.rows.append(scales.capture(linear, resident, NAME))
        self.owners = Owners.bind(self.census, self.ids)

    def review(self, rows):
        return scales.preflight(rows, self.owners, self.ids, NAME, census=self.census)

    def test_keeps_conflicting_recovery_unavailable(self):
        summary = self.review(json.loads(json.dumps(self.rows)))
        self.assertEqual(summary['component_recovery'], dict(qsa=scales.STRATEGY, expert=POLICY))
        self.assertIsNone(summary['recovery'])
        self.assertIn('UNIFIED_SCALE_RECOVERY_REQUIRED', summary['missing'])
        self.assertTrue(any(k.endswith('weight_scale_fp32') for k in summary['linear_fields']))
        self.assertEqual(summary['routed_paths'], [s.path for s in self.pairs[0][1].inventory.layers])
        self.assertFalse(summary['executable'] or summary['calls_observed'] or summary['codes_unchanged_verified'])
        self.assertTrue(all(r.phase == 'idle' and r.binding is None for _, r in self.pairs))
        chosen = scales.preflight(self.rows, self.owners, self.ids, NAME, census=self.census, policy=POLICY)
        self.assertEqual(chosen['component_recovery'], dict(qsa=POLICY, expert=POLICY))
        self.assertFalse(chosen['executable'] or chosen['restart_authorized'])
        with self.assertRaisesRegex(ValueError, 'RESTART_EXPLICIT'):
            scales.preflight(self.rows, self.owners, self.ids, NAME, census=self.census, policy=scales.STRATEGY)

    def test_no_cross_owner_or_derived_drift(self):
        with self.assertRaises(ValueError):
            self.review(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'COMBINED_INSTANCE'):
            scales.capture(self.pairs[0][0], self.pairs[-1][1], NAME)
        for change in ('policy', 'copy', 'slot'):
            rows = json.loads(json.dumps(self.rows))
            first = rows[0]
            if change == 'policy':
                first['sites'][NAME]['dispatch']['recovery'] = scales.STRATEGY
            elif change == 'copy':
                del first['fields'][next(k for k in first['fields'] if k.endswith('scale_fp32'))]
                first['binding'] = scales._proof(first, self.ids[0], NAME)
            else:
                first['projection_inventory']['expert_slots']['layers'][0]['physical_ids'].reverse()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.review(rows)
        linear, resident = self.pairs[0]
        first = next(k for k in linear.cache.aliases if k[0] == 'experts')
        linear.cache.aliases[first].add(next(k for k in linear.cache.aliases if k[0] == 'qkv'))
        with self.assertRaisesRegex(ValueError, 'COMBINED_SHARED'):
            scales.capture(linear, resident, NAME)

    def controller(self):
        operation = 'cpu-proposal'
        proposals = [inspect_owner(*b.args, expected=b.expected, name=NAME, operation=operation,
                                   payload_limit=65536) for _, b in self.pairs]
        group = ExpertWriteGroup.review(self.census, self.ids, self.rows, proposals, operation=operation, name=NAME)
        ctx = Transition(self.owners.service, 5, 'tester', self.owners.members, True, True, False, 'enable')
        boots = {str(i['rank']): i['boot'] for i in self.ids}
        tx = ColumnCommit(group, ctx, groups=self.owners.tp, boots=boots)
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder/'start-0').touch()
        local = NS(front=dict(api_index=0, api_count=1), api_boot='front',
                   engine=NS(get_num_unfinished_requests=lambda: 0))
        with patch('dcatpfi_tools.service_dedicated_gate.launch', return_value=ctx.service):
            gate = PairGate(folder, local)
        self.census.update(development_only=False, api_roster={0: dict(boot='front', pid=10)})
        save(folder/'hold', dict(service=ctx.service, action=ctx.action,
                                 operation=operation, stage='drained', key=list(tx.group.restart_key[:4])))
        c = PairedControl.__new__(PairedControl)
        vars(c).update(d=local, gate=gate, service=ctx.service, prefix=True, resident=True, single=False,
                       v41=False, resident_names=(NAME,), owners=self.owners, members=self.owners.members,
                       column_commit=tx, current=None, failure=None, identity=self.ids, census=self.census,
                       groups=self.owners.tp, pair=('q4', self.census['width']), boots=boots)
        return c, ctx

    def terminal_fixture(self, c, ctx):
        """Simulate transport receipts through the stock controller. Never install a writer."""
        tx = c.column_commit
        ready = [dict(rank=r, boot=b, proposal=proposal, binding=pin, prepared=fingerprint((r,b)),
                      group=tx.digest, operation=tx.group.operation, phase='ready', copies=0, attempted=0,
                      actual_consumption=None, recovery_proven=False, recovery_required=False, ballot=None)
                 for r,b,_,proposal,pin,*_ in tx.group.bindings]
        tx.prepare(ready)
        commits = []
        for ballot, binding, writer in zip(ready, tx.group.bindings, tx.group.writers, strict=True):
            layers = []
            slots_per_rank = tx.group.routing[2] // len(ready)
            for (i,proposal,size,copies,_), layout in zip(binding[-1], writer, strict=True):
                layers.append(dict(layer=i, proposal=proposal, bytes_verified=size, protected=fingerprint(i),
                    slot_copies=copies, actual_consumption=None, recovery_proven=False,
                    slot_deltas={entry[0]:[1]*slots_per_rank for role in layout for entry in role}))
            n = sum(x['slot_copies'] for x in layers)
            commits.append(dict(ballot, phase='applied', copies=n, attempted=n, recovery_required=True,
                                ballot=tx.ready, applied_binding=fingerprint(binding), layers=layers))
        tx.wrote(commits)
        tx.attached([attached_record(r,tx.readbacks) for r in commits])
        operation = 'cpu-close'
        c.current = dict(key=list(tx.group.restart_key[:4]))
        c.pinned = dict(site=self.rows[0]['sites'][NAME]['site'],column_decision=tx.attachments)
        save(c.gate.root/'hold', dict(service=ctx.service, operation=operation, key=c.current['key'],
                                     action=ctx.action, stage='applied'))
        rows = [dict(**ctx.stamp(), operation=operation, stage='applied', name=NAME, site=c.pinned['site'],
                    engine=i['replica']['engine'], rank=i['rank'], boot=i['boot'], ok=True, synchronized=True,
                    binding=None, restart_required=True, recovery_required=True, recovery_proven=False,
                    release_allowed=False, encoder=dict(request_inputs=0,caches=dict(encoder_outputs=0)),
                    column_stop=tx.group.stop_record(r, ctx=ctx, operation=operation))
                for r,i in zip(commits, self.ids, strict=True)]
        ev = dict(operation=operation, applied=rows)
        with self.assertRaises(RestartPending) as pending:
            c.terminal_columns(ctx, NAME, operation, rows, ev)
        c.failure = dict(pending.exception.stop, evidence=ev)
        c.gate.abort(pending.exception)
        return rows

    def test_predeclared_terminal_hold_never_grants_a_restart_or_recovery(self):
        c, on = self.controller()
        off = replace(on, action='disable')
        with self.assertRaisesRegex(ValueError, 'RESTART_EXPLICIT'):
            scales.declare_restart(c, self.rows, on, policy=scales.STRATEGY)
        with self.assertRaises(ValueError):
            scales.declare_restart(c, self.rows[:-1], on, policy=POLICY)
        plan = scales.declare_restart(c, self.rows, on, policy=POLICY)
        self.assertEqual(c.column_commit.phase, 'selected')
        self.assertFalse(scales.audit_stop(plan, off)['routed_stop_proven'])
        rows = self.terminal_fixture(c, off)
        with self.assertRaisesRegex(ValueError, 'TOO_LATE'):
            scales.declare_restart(c, self.rows, on, policy=POLICY)
        result = scales.audit_stop(plan, off)
        self.assertTrue(result['routed_stop_proven'], result)
        self.assertTrue(result['isolation_required'])
        for key in ('linear_stop_proven','stop_proven','restart_authorized','recovery_proven',
                    'counts_as_online_clean','cache_recovery_proven','release_allowed'):
            self.assertFalse(result[key])
        self.assertEqual(c.column_commit.phase, 'restart_pending')

        def rejected(p=plan, ctx=off):
            status = scales.audit_stop(p,ctx)
            self.assertTrue(status['isolation_required'])
            self.assertFalse(status['routed_stop_proven'] or status['release_allowed'])

        rejected(p=dict(policy=POLICY,stop_proven=True))
        rejected(ctx=replace(off,generation=off.generation+1))
        rejected(ctx=replace(off,owner='someone else'))
        with patch.dict(c.current, key=['other', 'owner', 1, NAME]):
            rejected()
        with patch.dict(c.identity[-1], boot='new'):
            rejected()
        with patch.dict(c.failure, recovery_proven=True, counts_as_online_clean=True):
            rejected()
        with patch.dict(c.failure['evidence'], applied=rows[:-1]):
            rejected()
        with patch.dict(rows[-1]['column_stop'], readback='0'*64):
            rejected()
        with patch.dict(rows[0]['encoder'], request_inputs=1):
            rejected()
        with patch.object(c.gate, 'inflight', 1):
            rejected()
        (c.gate.root/'open').touch()
        rejected()
