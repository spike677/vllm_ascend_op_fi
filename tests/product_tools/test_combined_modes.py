"""Same-inventory CPU replay for the default three reviewed projection modes."""
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_combined_session as rig
import test_composite_previous as previous
from dcatpfi_tools import service_combined as bridge
from dcatpfi_tools import service_dedicated_worker as worker
from dcatpfi_tools import service_ep_wire as wire
from dcatpfi_tools.service_paired_commands import records, render
from dcatpfi_tools.service_socket import MAX_RESPONSE
from dcatpfi_tools.b3_public_names import service_public_names


def defaults():
    return patch.dict(os.environ, DCAT_DEDICATED_DP='isolated-q4-2x2', DCAT_SERVICE_PROFILE='q4')


class QuantReplay(previous.PreviousReplay):
    """Force a reproducible rounding difference on a real inverse-mapped input."""
    rounding = False

    def dispatch(self, token_dispatch_input):
        d = super().dispatch(token_dispatch_input)
        if self.rounding:
            import torch
            pkt = token_dispatch_input
            local = pkt.routing.expert_map[pkt.topk_ids.long()] >= 0
            physical = d.combine_metadata.expanded_row_idx.abs().view_as(local)[local].long()
            # A known float divided by its scale is 0.8, with code 1.
            # No arithmetic on unrelated slots. Row 37 must retain the scale.
            d.hidden_states[physical, 0] = 1
            x = pkt.hidden_states[:, 0].float()[:, None].expand_as(local)[local]
            d.dynamic_scale[physical] = x * 1.25
        return d


def install(engine, local, stack):
    w = rig.Combined()
    stack.callback(w.doCleanups)
    with patch.object(rig.stack, 'Replay', QuantReplay):
        w.build(engine, local, declared=True)
    w.fixture.producers = []
    inventory = w.e.target.inventory
    proxy = NS(_dcat_producers=inventory, _dcat_service_identity=inventory.identity,
               model_runner=w.runner)
    bundle = bridge.startup(proxy)
    assert bridge.startup(proxy) is bundle
    return NS(proxy=proxy, rig=w, identity=inventory.identity, bundle=bundle)


def local_step(member, name, generation, stage, grant, enable):
    x, w = member.identity, member.rig
    stamp = dict(w.stamp if enable else w.off, generation=generation)
    operation = ('on' if enable else 'off') + str(generation)
    w.hold.update(stage=stage, action=stamp['action'], operation=operation,
                  key=[stamp['service'], stamp['owner'], generation, name])
    row = dict(stamp, ok=True, rank=x['rank'], boot=x['boot'], name=name, stage=stage, operation=operation)
    data = dict(name=name, stamp=stamp, operation=operation, site=bridge.site(name))
    if enable:
        data.update(grant)
    binding = worker._combined_step(member.proxy, stage, data, row)
    row['binding'] = list(binding.key) if binding and binding.key else None
    return row


def scale_forward(worker,idle):
    import torch
    batch=worker.schedule
    saved=vars(batch).copy()
    try:
        batch.queries_only=True
        batch.finished_req_ids=batch.preempted_req_ids=set()
        batch.scheduled_new_reqs=[NS(req_id=k) for k in batch.num_scheduled_tokens]
        for positions in ([0,1,0],[2,3,1]):
            batch.positions=torch.tensor(positions)
            if idle:
                worker.runner.execute_model(batch,dummy_run=True)
            else:
                previous.forward(worker,False)
            batch.scheduled_new_reqs=[]
            batch.positions.fill_(-1)
    finally:
        vars(batch).clear()
        vars(batch).update(saved)


def exercise(member, index, name, grant):
    def step(stage, enable=True):
        row = local_step(member, name, index, stage, grant, enable)
        assert row['ok'], row
        return row
    member.rig.fixture.rounding = bridge.CONTRACTS[name].mode == 'floor_fixed'
    prepared = step('drained')
    step('applied')
    try:
        engine=member.identity['replica']['engine']
        if bridge.CONTRACTS[name].mode=='previous_scale':
            scale_forward(member.rig,engine)
        else:
            previous.forward(member.rig,engine)
        snapshot = member.proxy._dcat_binding.worker_status()
    finally:
        step('drained', False)
        stopped = step('applied', False)
    assert stopped['final'] == snapshot
    member.rig.fixture.producers.clear()
    assert stopped['idle_audit'] and stopped['restored'] and stopped['bytes_verified']
    assert member.rig.runner.execute_model == member.rig.base
    return prepared, snapshot, stopped


def replay(folder):
    # The CPU mocks install process-wide operator objects. Bind from each
    # real inventory, collect all grants, then replay in reverse setup order
    # with that Worker's original mocked runtime active.
    with ExitStack() as stack:
        environ = stack.enter_context(defaults())
        environ.pop('DCAT_DEDICATED_TASK', None)
        path = Path(folder).resolve() / 'trial.json'
        if rig.service() is None:
            stack.enter_context(patch.object(rig.scope, 'installed', side_effect=rig.release))
        layers = [stack.enter_context(ExitStack()) for _ in range(4)]
        members = [install(*divmod(i, 2), layer) for i, layer in enumerate(layers)]
        ids = [m.identity for m in members]
        group = ids[0]['replica']
        boots = {str(x['rank']): x['boot'] for x in ids}
        census = dict(api_count=1, apis=[0], phase='startup', lb='internal', run=group['run'],
                      width=len(group['tp']), ep=group['ep'],
                      tp={x['replica']['engine']: x['tp'] for x in ids},
                      boots={x['rank']: x['boot'] for x in ids})
        owners = rig.Owners.bind(census, ids)
        bundles = [m.bundle for m in members]
        summaries = {name: bridge.assess(bundles, owners, ids, name) for name in bridge.names()}
        controller = NS(identity=ids, owners=owners, members=owners.members, boots=boots,
                        combined_by_name=summaries)
        targets = {n: {str(r[n]['rank']): r[n]['binding'] for r in bundles} for n in summaries}
        path.write_text(json.dumps(dict(scope='isolated-development', boots=boots,
                             expires=int(time.time()) + 600, targets=targets)), encoding='utf-8')
        if os.name != 'nt':
            path.chmod(0o400)
        environ['DCAT_SERVICE_TRIAL_FILE'] = str(path)
        grants = {}
        for name in summaries:
            sites = {m.identity['rank']: worker._combined_site(m.proxy, name, boots) for m in members}
            selection = bridge.selection(controller, sites, name)
            grants[name] = dict(boots=boots, permit=selection['permit'], witnesses=targets[name])
        sessions = {}
        refused = []
        for m, layer in reversed(list(zip(members, layers, strict=True))):
            environ['DCAT_SERVICE_TRIAL_FILE'] = str(path)
            for index, name in enumerate((*summaries, bridge.saturation()), 1):
                entry = exercise(m, index, name, grants[name])
                sessions.setdefault((index, name), []).insert(0, entry)
            if m is members[0]:
                one, two = bridge.names()[:2]
                wrong = local_step(m, two, index+1, 'drained', grants[one], True)
                old = local_step(m, two, index, 'drained', grants[two], True)
                refused.extend([wrong, old])
            layer.close()
        return controller, bundles, sessions, refused


class CombinedModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            cls.control, cls.bundles, cls.sessions, cls.refused = replay(folder)

    def setUp(self):
        self.enterContext(patch.object(rig.scope, 'installed', side_effect=rig.release))
        environ = self.enterContext(defaults())
        environ.pop('DCAT_DEDICATED_TASK', None)

    def test_explicit_task_stays_single_name_and_default_export_tracks_modes(self):
        public = service_public_names(model='q4')
        options = records(set(public))
        self.assertEqual({v['public'] for v in options},
                         {'quant.saturation', 'projection.input_buffer_swap', 'quant.activation_requant'})
        self.assertEqual({v['internal'] for v in options}, set(bridge.SUPPORTED))
        self.assertTrue(all(not v['target_filter'] and v['dcat']['enable'] == ['dcat', 'inject', v['public']]
                            for v in options))
        self.assertEqual(render(options).count(b'mechanism = '), 3)
        with patch.dict(os.environ, DCAT_DEDICATED_TASK='q4-combined'):
            old, = records(set(public))
            self.assertEqual(old['internal'], bridge.saturation())

    def test_wrong_permission_and_same_generation_do_not_replace_idle_binding(self):
        wrong, old = self.refused
        for result in self.refused:
            self.assertTrue(result['refused'])
            self.assertIsNone(result['binding'])
        self.assertIn('COMBINED_SELECTION_DRIFT', wrong['error'])
        self.assertIn('COMPOSITE_HANDOFF', old['error'])

    def test_one_missing_candidate_does_not_remove_the_other_two(self):
        c = self.control
        one, two, three = bridge.names()
        bundles = deepcopy(self.bundles)
        del bundles[1][two]
        for name in (one, three):
            self.assertIn('binding', bridge.assess(bundles, c.owners, c.identity, name))
        self.assertNotIn('binding', bridge.assess(bundles, c.owners, c.identity, two))
        bundles[1][two] = bundles[1][one]
        self.assertNotIn('binding', bridge.assess(bundles, c.owners, c.identity, two))
        with self.assertRaisesRegex(ValueError, 'COMBINED_STALE'):
            bridge.startup_item(bundles[1][one], two)

    def check_pages(self, reply):
        encoded = wire._json(reply)
        header, *blocks = wire.segments('status', encoded, MAX_RESPONSE)
        restored = wire.read_pages(BytesIO(b''.join(blocks)), 'status', json.loads(header), MAX_RESPONSE)
        self.assertEqual(wire._json(restored), encoded)
        invalid = json.loads(header)
        invalid['receipt']['combined']['key'][-1] = 'b3.row40.unrelated'
        with self.assertRaisesRegex(ValueError, 'SERVICE_INCOMPLETE_REPLY'):
            wire.read_pages(BytesIO(b''.join(blocks)), 'status', invalid, MAX_RESPONSE)

    def test_status_rejects_wrong_mode_stale_member_or_missing_undo(self):
        c = self.control
        one, name, _ = bridge.names()
        sites = [s[name] for s in self.bundles]
        source = [row[1] for row in self.sessions[2, name]]

        def check(reports):
            return bridge.joined_status(reports, sites, c.owners, c.identity,
                                        key=source[0]['key'], operation=source[0]['operation'])

        wrong = list(source)
        wrong[-1] = self.sessions[1, one][-1][1]
        with self.assertRaisesRegex(ValueError, 'COMBINED_STATUS_MEMBER'):
            check(wrong)
        bad = deepcopy(source)
        bad[0]['branches']['qsa']['events']['restored_rows'] -= 1
        with self.assertRaisesRegex(ValueError, 'COMBINED_BORROW_RESTORE'):
            check(bad)

    def test_one_startup_four_members_and_a_return_to_the_initial_mode(self):
        for (index, name), rows in self.sessions.items():
            with self.subTest(name=name, generation=index):
                c = self.control
                sites = [item[name] for item in self.bundles]
                prepared, status, stopped = map(list, zip(*rows, strict=True))
                bridge.verify_prepared(prepared, {str(s['rank']): s for s in sites}, c.owners, name)
                descriptor = dict(c.__dict__, active_discovery={str(s['rank']): s for s in sites},
                                  current=dict(key=status[0]['key']), held=prepared)
                with self.assertRaisesRegex(ValueError, 'COMBINED_PLAN_MISSING'):
                    bridge.reconcile(NS(**descriptor), deepcopy(status))
                descriptor['_active_plan'] = bridge.service_plan(name, c.owners, sites)
                samples = deepcopy(status)
                summary = bridge.reconcile(NS(**descriptor), samples)
                self.assertEqual(bridge.finish(NS(**descriptor), deepcopy(stopped)), summary)
                self.assertEqual(summary['key'][2:], [index, name])
                self.assertEqual(summary['effective_tokens'], 3)
                self.assertEqual([r['reason'] for r in summary['missing']],
                                 [] if name == previous.NAME else ['FUSED_SOURCE_UNEXPOSED'])
                for member, item in zip(summary['members'], c.identity, strict=True):
                    if item['replica']['engine']:
                        self.assertEqual(member['qsa_reads'], 0)
                        self.assertEqual(member['remote_to_idle'], member['expert_pairs'])
                    else:
                        self.assertGreater(member['qsa_changed_reads'], 0)
                    self.assertGreater(member['expert_changed_calls'], 0)
                ranks = [dict(rank=s['rank'], ok=True, value=dict(report=s)) for s in samples]
                self.check_pages(dict(exit_code=0, active_key=descriptor['current'],
                                      identity=c.identity, ranks=ranks, combined=summary))
