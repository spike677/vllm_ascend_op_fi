"""CPU bindings only. No RPC, attach, permit, model request or device access."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_qsa_replicas as fixture
from test_projection_manifest import release
from fault_injection.b3 import service_combined_scope as combined
from fault_injection.b3 import service_expert_binding as ep, service_qsa_replicas as qsa
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_snapshot_ownership import Owners


class AscendW4A8DynamicFusedMoEMethod:
    use_expert_weight_list = False
    is_per_channel_weight = True

    def supports_fused_activation(self, activation):
        return activation == 'silu'

    def apply_gmm1_act_quant(self):
        raise AssertionError('GMM during preflight')

    apply_gmm2 = apply_gmm1_act_quant


def pair(rig, rank, digest, plan, comm):
    """Supply CPU modules in place of the device implementation and its storage."""
    _, seed = rig.make(rank)
    runner, identity = seed.runner, seed.identity
    identity.update(prefix=True, eager=True, async_scheduling=True, capacity=8)
    group = identity['replica']
    cfg = runner.vllm_config.model_config.hf_text_config
    cfg.moe_intermediate_size = 4
    plan['geometry'] = seed.cache.geometry
    count = len(group['ep'])
    local = cfg.num_experts // count
    mine = group['ep'].index(rank)
    comm.token_dispatcher = NS(top_k=cfg.num_experts_per_tok, num_experts_local=local)
    for index, layer in enumerate(runner.model.language_model.model.layers):
        layer.layer_idx = index
        m = layer.mlp.experts.routed_experts
        m.router = NS()
        m.activation = 'silu'
        m.global_redundant_expert_num = 0
        m.apply_router_weight_on_input = False
        m.quant_method.quant_method = AscendW4A8DynamicFusedMoEMethod()
        m.moe_config = NS(tp_size=1, tp_rank=0, dp_size=len(group['dp']), dp_rank=group['engine'],
                          ep_size=count, ep_rank=mine, sp_size=1, pcp_size=1, is_sequence_parallel=False,
                          num_experts=cfg.num_experts, num_local_experts=local, dp_group=NS(ranks=group['dp']))
        m.ascend_expert_map = torch.full((cfg.num_experts,), -1, dtype=torch.int32)
        m.ascend_expert_map[local*mine:local*(mine+1)] = torch.arange(local)
    cache = BoundInventory(runner, identity, identity['boot'], digest, plan)
    columns = len(identity['tp']) > 1
    with patch.object(qsa, 'runner_signature', return_value=seed.signature):
        a = qsa.Inventory(runner, identity, cache, seed.ops, names=qsa.TRANSIENT)
    with patch.multiple(ep, unsharded=lambda *a: True, shape=lambda m: (cfg.num_experts, 0, cfg.hidden_size),
                        dimensions=lambda *a, **k: None,
                        inspect_path=lambda *a: comm):
        b = ep.Inventory(runner, identity, cache, seed.ops, names=ep.EP_ALL,
                         ep_reader=NS(layer_scope=True, column_packets=columns), ep_layers=True)
    return a, b


class Combined(unittest.TestCase):
    def build(self, column=True):
        rig = fixture.Replicas()
        rig.setUp()
        self.addCleanup(rig.doCleanups)
        if column:
            rig.owners = Owners('service', ((11, 5), (4, 12)), (5, 4, 12, 11),
                                ('b11', 'b5', 'b4', 'b12'), (4, 5, 11, 12), (0, 1, 0, 1))
        self.owners = rig.owners
        digest, doc = release()
        self.name = next(c['name'] for c in doc['contracts'] if c['row'] == 9)
        self.plan = doc['models']['q4']
        comm = NS()
        for p in (patch.object(combined, 'installed', return_value=(digest, doc)),
                  patch.object(ep, 'gather_for', return_value=comm)):
            p.start()
            self.addCleanup(p.stop)
        self.pairs = [pair(rig, rank, digest, self.plan, comm) for rank in self.owners.members]
        self.ids = [a.identity for a, _ in self.pairs]
        self.rows = [combined.capture(a, b, self.name) for a, b in self.pairs]

    def review(self, rows):
        return combined.preflight(rows, self.owners, self.ids, self.name)

    def check_scope(self):
        result = self.review(self.rows)
        self.assertEqual(result['members'], list(self.owners.members))
        self.assertEqual(result['recovery'], 'release_private')
        count = self.plan['geometry']['num_hidden_layers']
        self.assertEqual(len(result['scope']['w13']), count)
        self.assertEqual(len(result['scope']['qsa']), len(self.pairs[0][0].layers))
        self.assertEqual(result['missing'], [dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED',
                                                  paths=result['scope']['w13'])])
        self.assertFalse(result['executable'] or result['qualification_granted'] or result['calls_observed'])

    def test_startup_closure_reuses_inventory_without_grant(self):
        from dcatpfi_tools import service_combined as bridge
        from dcatpfi_tools.service_ep_stack_call import ColumnLayerSession
        self.build()
        rows = []
        for linear, expert in self.pairs:
            worker = NS(_dcat_producers=linear)
            with patch.object(ep, 'Inventory', return_value=expert) as make:
                rows.append(bridge.startup(worker))
                self.assertIs(bridge.startup(worker), rows[-1])
                self.assertEqual(make.call_count, 1)
                self.assertEqual(make.call_args.kwargs['ep_reader'], ColumnLayerSession)
            with self.assertRaisesRegex(ValueError,'COMBINED_STALE'):
                worker._dcat_combined[0].session(dict(rows[-1], boot='old'))
        report=bridge.assess(rows, self.owners, self.ids)
        self.assertEqual(report['binding'],self.review(rows)['binding'])
        self.assertEqual(report['reason'],'COMBINED_SOURCE_INCOMPLETE')
        self.assertFalse(report['executable'])
        self.assertNotIn('permit',report)
        for invalid in (rows[::-1],rows[:-1],[None,*rows[1:]]):
            refused=bridge.assess(invalid,self.owners,self.ids)
            self.assertEqual(refused['reason'],'COMBINED_BINDING_INCOMPLETE')
        worker=NS(_dcat_producers=self.pairs[0][0])
        with patch.object(bridge,'bind',side_effect=ValueError('UNAVAILABLE_COMPANION')):
            missing=bridge.startup(worker)
        refused=bridge.assess([missing,*rows[1:]],self.owners,self.ids)
        self.assertIn('UNAVAILABLE_COMPANION',refused['missing'][0]['reason'])
        self.assertIs(worker._dcat_producers,self.pairs[0][0])

    def test_tp_columns_and_different_ep_order(self):
        self.build()
        self.check_scope()
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[:-1] + [self.rows[0]]):
            with self.assertRaises(ValueError):
                self.review(rows)
        unpaired = deepcopy(self.rows)
        del unpaired[0]['binding']
        with self.assertRaisesRegex(ValueError, 'COMBINED_BINDING'):
            self.review(unpaired)
        other = deepcopy(self.rows)
        other[1]['expert'] = self.rows[-1]['expert']
        other[1]['binding'] = combined._proof(other[1], self.ids[1])
        with self.assertRaisesRegex(ValueError, 'COMBINED_EXPERT_WITNESS'):
            self.review(other)
        self.ids[-1]['boot'] = 'replacement'
        with self.assertRaises(ValueError):
            self.review(self.rows)

    def test_blue_and_live_rebinding(self):
        self.build(False)
        self.check_scope()
        a, b = self.pairs[0]
        with self.assertRaisesRegex(ValueError, 'COMBINED_INSTANCE'):
            combined.capture(a, self.pairs[1][1], self.name)
        # The extended model.1 declaration also supports row 10. Binding the
        # same inventories never authorizes reusing them as a row 9 receipt.
        shared = ep.EP_SHARED[0]
        rows = [combined.capture(linear, expert, shared) for linear, expert in self.pairs]
        report = combined.preflight(rows, self.owners, self.ids, shared)
        self.assertEqual(report['members'], list(self.owners.members))
        self.assertFalse(report['executable'] or report['qualification_granted'])
        with self.assertRaises(ValueError):
            self.review(rows)
        with self.assertRaisesRegex(ValueError, 'COMBINED_PRIMITIVE'):
            combined.capture(a, b, ep.ROUTE_NAMES[0])
        key = next(iter(a.cache.aliases))
        a.cache.aliases[key].add(('foreign', 0))
        with self.assertRaisesRegex(ValueError, 'COMBINED_SHARED'):
            combined.capture(a, b, self.name)

    def test_self_consistent_but_wrong_dispatch(self):
        self.build()
        for kind, mutate in (
            ('qsa', lambda d: d['readers'][0].update(index=d['readers'][-1]['index'])),
            ('qsa', lambda d: d.update(recovery='temporary_packet')),
            ('expert', lambda d: d.update(recovery='snapshot_with_readback')),
            ('expert', lambda d: d.update(mode='previous')),
            ('expert', lambda d: d.update(column_return=None)),
            ('expert', lambda d: d.update(opaque_activation_layers=[])),
            ('expert', lambda d: d['paths'].pop()),
            ('expert', lambda d: d.update(selection='stale')),
        ):
            rows = deepcopy(self.rows)
            for row, ident in zip(rows, self.ids, strict=True):
                site = row[kind]
                mutate(site['dispatch'])
                site['witness'] = combined.location_identity(ident, site['site'], site['method'],
                    site['ownership'], dict(ticket=site['ticket'], dispatch=site['dispatch']))
                row['binding'] = combined._proof(row, ident)
            with self.subTest(kind=kind, mutate=mutate), self.assertRaises(ValueError):
                self.review(rows)
