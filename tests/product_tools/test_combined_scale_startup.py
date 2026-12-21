"""Row 21 startup discovery is read-only, even for a complete four-worker binding."""
import json
import os
import unittest
from copy import copy
from types import SimpleNamespace as NS
from unittest.mock import patch

import test_combined_scales as fixture
from dcatpfi_tools import b3_cli, service_combined as combined, service_discovery
from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_ep_stack_call import ColumnLayerSession
from dcatpfi_tools.service_replicas import capture_id
from dcatpfi_tools.service_socket import MAX_RESPONSE
from fault_injection.b3 import service_combined_scope, service_expert_binding as routed


NAME = fixture.NAME
PUBLIC = 'weight.scale_corruption'
INCOMPLETE = 'COMBINED_SCALE_BINDING_INCOMPLETE'
UNAVAILABLE = 'COMBINED_SCALE_TERMINAL_CONTROL_REQUIRED'


def immediate(coro):
    """A catalogue read in this fixture must finish without server I/O."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coro.close()
    raise AssertionError('unexpected asynchronous work')


class ScaleStartup(unittest.TestCase):
    def setUp(self):
        env = self.enterContext(patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4',
                                           DCAT_DEDICATED_DP='isolated-q4-2x2'))
        for key in ('DCAT_DEDICATED_TASK', 'DCAT_SERVICE_TRIAL_FILE', 'DCAT_QUANT_SAMPLE',
                    'DCAT_TP_PROFILE', 'DCAT_CAPABILITY_DEPLOYMENT'):
            env.pop(key, None)
        s = self.group = fixture.ScaleScope()
        self.addCleanup(s.doCleanups)
        owner = fixture.slots.owner_fixture

        def startup_owner(*args, **kwargs):
            # Pin the run before the fixture forms any W4/W8 binding.
            s.census['run'] = 'a' * 32
            kwargs['view']['identity'][0]['replica']['run'] = s.census['run']
            return owner(*args, **kwargs)

        with patch.object(fixture.slots, 'owner_fixture', side_effect=startup_owner):
            s.setUp()
        self.enterContext(patch.object(service_combined_scope, 'installed', fixture.scales.installed))
        self.workers = []
        for a, _ in s.pairs:
            primary = routed.Inventory(a.runner, a.identity, a.cache, a.ops, names=routed.EP_ALL,
                                       ep_reader=ColumnLayerSession, ep_layers=True)
            self.workers.append(NS(_dcat_producers=primary, model_runner=a.runner,
                                   _dcat_service_identity=a.identity, _dcat_projection_cache=(a.cache, None)))
        self.temporary = [combined.startup(w) for w in self.workers]
        for path in ('fault_injection.b3.service_projection_snapshots.SnapshotSet.__init__',
                     'fault_injection.b3.service_admission.permit', 'dcatpfi_tools.service_dedicated.permit',
                     'dcatpfi_tools.service_combined.ScalePair.session'):
            self.enterContext(patch(path, side_effect=AssertionError(path)))

    def collect(self):
        return [combined.persistent_startup(w)[NAME] for w in self.workers]

    def assess(self, rows):
        s = self.group
        return combined.assess_persistent(rows, s.owners, s.ids, s.census, NAME)

    def assert_read_only(self, summary, reason):
        self.assertEqual(summary['name'], NAME)
        self.assertEqual(summary['reason'], reason)
        self.assertEqual(summary['recovery'], 'RESTART_REQUIRED')
        self.assertEqual(summary['execution_scope'], 'joint_scales')
        for key in ('restart_authorized', 'executable', 'calls_observed', 'counts_as_online_clean',
                    'qualification_granted'):
            self.assertIs(summary[key], False)

    def test_bind_once_and_report_physical_inventory_without_permission(self):
        s = self.group
        with patch.object(service_discovery, 'projection_sites', wraps=service_discovery.projection_sites) as scan:
            rows = self.collect()
            self.assertEqual(rows, s.rows)
            self.assertEqual(scan.call_count, len(s.owners.members))
            cached = [w._dcat_persistent[1][NAME] for w in self.workers]
            self.assertEqual(self.collect(), rows)
            self.assertEqual(scan.call_count, len(s.owners.members))
        for w, saved in zip(self.workers, cached, strict=True):
            self.assertIs(w._dcat_persistent[1][NAME], saved)
            pair, report = saved
            self.assertIs(pair.linear.cache, w._dcat_producers.cache)
            self.assertEqual(pair.receipt(), report)
            self.assertEqual(pair.resident.phase, 'idle')
            self.assertIsNone(pair.resident.binding)
        result = self.assess(json.loads(json.dumps(rows)))
        self.assert_read_only(result, UNAVAILABLE)
        evidence = fixture.scales.preflight(s.rows, s.owners, s.ids, NAME, census=s.census, policy=fixture.POLICY)
        for key in ('version', 'manifest', 'binding'):
            self.assertEqual(result[key], evidence[key])
        self.assertEqual(result['linear_fields'], len(evidence['linear_fields']))
        self.assertEqual(result['expert_layers'], len(evidence['routed_paths']))

    def test_both_commands_share_discovery_but_not_targets_or_permits(self):
        from fault_injection.b3.service_persistent_spec import WEIGHT_NAME, persistent_spec
        from fault_injection.b3.service_scale_plan import grant_scope
        s = self.group
        with patch.object(service_discovery, 'projection_sites', wraps=service_discovery.projection_sites) as scan:
            actual = [combined.persistent_startup(w) for w in self.workers]
            self.assertEqual(self.collect(), s.rows)
            self.assertEqual(scan.call_count, len(s.owners.members))
        for w in self.workers:
            pairs = w._dcat_persistent[1]
            self.assertIs(pairs[NAME][0].linear, pairs[WEIGHT_NAME][0].linear)
        groups = dict(owners=s.owners, identities=s.ids, census=s.census, policy=fixture.POLICY)
        grants = {}
        for name in (NAME, WEIGHT_NAME):
            rows = [r[name] for r in actual]
            grants[name] = grant_scope(rows=rows, **groups)
            self.assertTrue(all(set(r['sites']) == {persistent_spec(name).routed_name} for r in rows))
            wrong = [*rows[:-1], actual[-1][NAME if name == WEIGHT_NAME else WEIGHT_NAME]]
            with self.assertRaises(ValueError):
                grant_scope(rows=wrong, **groups)
        for rank in s.owners.members:
            self.assertNotEqual(grants[NAME]['witnesses'][str(rank)], grants[WEIGHT_NAME]['witnesses'][str(rank)])
        control = self.controller(s.rows, bundles=actual)
        spec = persistent_spec(WEIGHT_NAME)
        for verb in ('list','show','inject'):
            result = self.command(control, verb, name=WEIGHT_NAME, public=spec.public, row=spec.row)
            summary = result['combined_by_name'][WEIGHT_NAME] if verb == 'list' else result['combined_startup']
            self.assertEqual(summary['execution_scope'], 'joint_codes')
            self.assertEqual(summary['linear_fields'], 20)
            self.assertEqual(summary['expert_layers'], 40)
            if verb == 'show':
                for item in result['ranks']:
                    recipe = item['value']['recipe']
                    self.assertEqual(recipe['execution_scope'], summary['execution_scope'])
                    self.assertEqual(recipe['recovery'], summary['recovery'])
                    for role in ('linear', 'routed'):
                        self.assertEqual(recipe['physical_operands'][role], summary['variant'][role])
            self.assertEqual(summary['variant']['routed']['gain'], 6)
            self.assertEqual(summary['variant']['linear']['gain'], 96)
            self.assertFalse(summary['executable'] or summary['restart_authorized'])
        self.assertIsNone(control.current)

    def test_single_worker_drift_preserves_original_binding(self):
        rows = self.collect()
        w = self.workers[-1]
        primary, saved = w._dcat_producers, w._dcat_persistent
        for change in (patch.object(w, '_dcat_producers', copy(primary)),
                       patch.object(primary, 'epoch', 'another-boot'),
                       patch.dict(primary.identity, boot='another-boot'),
                       patch.object(primary, 'runner', copy(primary.runner)),
                       patch.object(primary, 'cache', copy(primary.cache))):
            with self.subTest(change=change), change:
                stale = self.collect()
                self.assertEqual(stale[:-1], rows[:-1])
                self.assertEqual(stale[-1]['reason'], 'COMBINED_SCALE_STALE')
                self.assertIs(w._dcat_persistent, saved)
                self.assert_read_only(self.assess(stale), INCOMPLETE)
        self.assertEqual(self.collect(), rows)

    def test_absent_duplicate_wrong_order_stale_or_mutated_receipt(self):
        rows = self.collect()
        for candidate in (rows[:-1], rows[:-1] + rows[:1], rows[::-1], rows[:-1] + [None],
                          rows[:-1] + [dict(rows[-1], boot='other')],
                          rows[:-1] + [dict(rows[-1], binding='b' * 64)],
                          rows[:-1] + [dict(rows[-1], fields={})]):
            summary = self.assess(candidate)
            self.assert_read_only(summary, INCOMPLETE)
            self.assertNotIn('binding', summary)
            self.assertTrue(summary['missing'])

    def controller(self, rows, *, bundles=None):
        s = self.group
        front = dict(run=s.census['run'], profile='q4', port=8181, api_count=1, api_index=0,
                     width=s.census['width'], lb='internal', engines=list(s.census['tp']))
        census = dict(s.census, operation=capture_id(front, 'startup'), port=front['port'],
                      development_only=False, async_scheduling=True, api_roster={0: dict(boot='api', pid=1)})
        local = NS(front=front, members=s.owners.members, identity=s.ids,
                   boots={str(i['rank']): i['boot'] for i in s.ids}, groups=census['tp'],
                   combined_startup=self.temporary, persistent_startup=bundles or [{NAME:r} for r in rows])
        control = PairedControl(NS(index=0, local=local, quarantined=False, inflight=0), census)

        async def other_sites(stage, **kw):
            self.assertEqual(stage, 'resolve')
            self.assertNotIn(NAME, kw['names'])
            return [dict(rank=r, sites={n: dict(reason='ValueError SERVICE_READ_ONLY') for n in kw['names']})
                    for r in control.members]

        control.rpc = other_sites
        return control

    def command(self, control, verb, *, name=NAME, public=PUBLIC, row=21):
        values = b3_cli.parse(['list', '--row', str(row)] if verb == 'list' else [verb, public])
        routed_values = copy(values)
        if values.name:
            routed_values.name = b3_cli.internal_name(values.name, b3_cli.PUBLIC)
            self.assertEqual(routed_values.name, name)
        result = b3_cli.execute(routed_values, lambda action, payload: immediate(control.command(action, payload)))
        size = len(json.dumps(result, allow_nan=False, separators=(',', ':')).encode()) + 1
        self.assertLess(size, MAX_RESPONSE)
        lines = '\n'.join(b3_cli.render(values, result))
        self.assertIn('RESTART_REQUIRED', lines)
        return result

    def check_controller(self, rows, reason):
        control = self.controller(rows)
        summary = self.assess(rows)
        self.assert_read_only(summary, reason)
        sites = immediate(control.resolve([NAME], catalogue=True))
        site = dict(reason=reason, recovery='RESTART_REQUIRED', restart_authorized=False, executable=False)
        self.assertEqual(sites, {NAME: site})
        for verb in ('show', 'list'):
            response = self.command(control, verb)
            self.assertEqual(response['sites'][NAME], site)
            reported = response['combined_by_name'][NAME] if verb == 'list' else response['combined_startup']
            self.assertEqual(reported, summary)
            self.assertEqual([row['rank'] for row in response['ranks']], list(self.group.owners.members))
            for row in response['ranks']:
                value = row['value']['recipes'][NAME] if verb == 'list' else row['value']
                self.assertFalse(value['supported'])
                self.assertEqual(value['recipe']['recovery'], 'RESTART_REQUIRED')
                self.assertTrue(value['recipe']['requires_restart_authorization'])
                self.assertFalse(value['recipe']['counts_as_online_clean'])
                self.assertEqual(value['reason'], reason)
        denied = self.command(control, 'inject')
        self.assertEqual(denied['exit_code'], 4)
        self.assertEqual(denied['reason'], reason)
        self.assertEqual(denied['combined_startup'], summary)
        self.assertTrue(denied['state_unchanged'])
        self.assertIsNone(control.current)
        self.assertEqual(control.generation, 0)

    def test_cli_complete_group_still_needs_terminal_control(self):
        self.check_controller(self.collect(), UNAVAILABLE)

    def test_cli_missing_or_replaced_worker_keeps_the_whole_group_read_only(self):
        rows = self.collect()
        self.check_controller(rows[:-1], INCOMPLETE)
        self.check_controller(rows[:-1] + [dict(rows[-1], boot='stale')], INCOMPLETE)

    def test_local_filter_cannot_replace_the_full_restart_scope(self):
        control = self.controller(self.collect())
        result = immediate(control.command('enable', dict(name=NAME, target_filter={'layers': [1]})))
        self.assertEqual(result['code'], 'COMBINED_PARTIAL_SELECTION')
        self.assertTrue(result['state_unchanged'])
        self.assertIsNone(control.current)
        self.assertEqual(control.generation, 0)

    def test_cli_one_worker_without_inventory_prevents_group_claim(self):
        w = self.workers[-1]
        w._dcat_projection_cache = (None, 'NO_LOCAL_INVENTORY')
        rows = self.collect()
        self.assertIn('reason', rows[-1])
        self.assertEqual(self.assess(rows)['missing'], [dict(rank=rows[-1]['rank'], reason=rows[-1]['reason'])])
        self.check_controller(rows, INCOMPLETE)
