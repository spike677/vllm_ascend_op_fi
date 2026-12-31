"""Native command spelling, instance visibility and boot authority are distinct."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from dcatpfi_tools import b3_public_names as public, records, service_entry, service_socket
from dcatpfi_tools import service_dedicated_worker as worker, service_paired_commands as export
from dcatpfi_tools.service_control import Controller
from fault_injection.b3 import service_catalogue as c, service_model_manifest as model
from fault_injection.b3 import service_projection_plan as plans
from fault_injection.b3.bindings import adapters, config, declarations

ROOT = Path(__file__).resolve().parents[2]
NOISE = 'sampling.exponential_noise'
COUNTER = 'sampling.repeat_counter'
ACTIONS = {'inject': 'enable', 'show': 'show', 'query': 'status', 'clean': 'disable'}


class PrecisionCommands(unittest.TestCase):
    def setUp(self):
        from test_projection_manifest_cli import resource
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.enterContext(patch.dict(os.environ))
        for key in tuple(os.environ):
            if key.startswith('DCAT_'):
                del os.environ[key]
        os.environ.update(HOME=str(self.root), USERPROFILE=str(self.root),
                          DCAT_B3_OPERATIONS=str(self.root / 'receipts'))
        self.enterContext(patch.object(plans, 'checked_resource', side_effect=resource))
        for cached in (plans.bundled, model._pin, config._load, config._default):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.precision = {name for name, line, _ in export.standard_names().values() if line == 'precision'}
        self.assertEqual(len(self.precision), 46)
        self.boots = {'0': 'first', '1': 'second'}

    def configure(self, profile='q4_bf16', permit=None):
        src = ROOT / 'models' / (profile + '.model.json')
        path = self.root / 'accuracy_injection_precision.json'
        path.write_text(json.dumps(dict(model=str(src), model_sha256=sha256(src.read_bytes()).hexdigest(),
                                        permit=sorted(self.precision if permit is None else permit))))
        os.environ['DCAT_CONFIG'] = str(path)
        self.active = model.service(check_request=True)
        self.cfg = config.settings()
        with patch.object(service_socket, 'address', return_value=self.cfg.socket):
            run = config.begin(self.cfg)
        self.addCleanup(config.finish, self.cfg, run)
        self.file = self.cfg.directory() / 'permit.json'
        self.addCleanup(lambda: self.file.exists() and self.file.chmod(0o600))

    def publish(self, branch='kernel_override', *, missing=None):
        names = worker.scope()
        rows = []
        for rank, boot in self.boots.items():
            sites = {n: dict(witness=n+rank, reason='ValueError SERVICE_READ_ONLY') for n in names}
            if c.SAMPLING_NAME in names:
                sites[c.SAMPLING_NAME].update(branch=branch, dispatch=dict(model=adapters.sampling_key(branch)))
            if missing and rank == '1':
                del sites[missing]['witness']
            rows.append(dict(rank=int(rank), boot=boot, sites=sites))
        config.publish(self.cfg, NS(boots=self.boots), rows, names)
        receipt = json.loads(self.file.read_bytes())
        self.assertEqual(receipt['boots'], self.boots)
        self.assertTrue(all(set(target) == self.boots.keys() for target in receipt['targets'].values()))
        return receipt['targets']

    def test_full_permit_is_intersected_with_scope_and_all_rank_witnesses(self):
        self.configure()
        missing = public.service_commands()['norm.output_gain']['internal_name']
        granted = self.publish(missing=missing)
        self.assertEqual(set(granted), set(worker.scope()) - {missing})
        self.assertIn(c.SAMPLING_NAME, granted)
        self.assertNotIn(c.PCP_NAME, granted)
        self.assertNotIn(c.PAGE_TILING, granted)
        self.assertNotIn(public.service_commands()['quant.saturation']['internal_name'], granted)
        self.assertNotIn(c.EXPERT_BIT, granted)

    def test_static_sampler_never_grants_the_other_live_cause(self):
        self.configure('v41', [NOISE])
        self.assertEqual(public.sampling_public(config.sampling_family()), NOISE)
        self.assertEqual(self.publish(), {})
        self.assertEqual(public.sampling_public(config.sampling_family()), COUNTER)

    def test_one_requested_command_grants_only_its_target(self):
        self.configure('q4', ['norm.output_gain'])
        name = public.service_commands()['norm.output_gain']['internal_name']
        self.assertEqual(self.publish(), {name: {'0': name+'0', '1': name+'1'}})

    def test_historical_sampler_spelling_does_not_authorize_a_different_sampler(self):
        self.configure('v41', [public.SAMPLING_COMPAT])
        self.assertEqual(self.publish(), {})

    def test_explicit_expert_key_and_single_sampler(self):
        self.configure('v41', [c.BIT_COMMAND, NOISE, public.SAMPLING_COMPAT])
        self.assertEqual(set(self.publish('exponential_noise')), {c.EXPERT_BIT, c.SAMPLING_NAME})

    def test_unknown_permit_fails_before_boot_publication(self):
        self.configure(permit=self.precision | {'quant.saturatoin'})
        with self.assertRaisesRegex(ValueError, '^PRECISION_PERMIT_NAME$'):
            self.publish()
        self.assertFalse(self.file.exists())
        self.assertFalse((self.cfg.directory() / 'sampling').exists())

    def test_pcp_only_topology_issues_only_restore(self):
        self.configure('q4')
        with patch('fault_injection.b3.bindings.topology.pcp_size', return_value=2):
            self.assertEqual(set(self.publish()), {c.PCP_NAME})

    def connect(self, profile='q4_bf16', branch='kernel_override'):
        self.configure(profile)
        self.publish(branch)
        self.attach(branch)

    def attach(self, branch):
        ctl = self.controller = Controller(NS(vllm_config=NS(parallel_config=NS(tensor_parallel_size=2))))
        ctl.members = (0, 1)
        role = next(a.projection.role for a in adapters.LAYOUTS if a.key == self.active.release.family)
        ctl.identity = [dict(rank=i, sampling_adapter=adapters.sampling_key(branch),
                             runtime=dict(model_role=role)) for i in ctl.members]
        ctl.rpc = AsyncMock(return_value=[dict(rank=i, ok=True, binding=None, report={}, trace=[])
                                          for i in ctl.members])
        ctl.resolve = AsyncMock(side_effect=lambda names: {
            n: dict(reason='ValueError SERVICE_READ_ONLY') for n in names})
        self.enterContext(patch('dcatpfi_tools.service_install.check_owners'))
        self.enterContext(patch.object(service_socket, 'call',
                                      lambda verb, data: asyncio.run(ctl.command(verb, data))))

    def cli(self, registry, args, rc=0, *, exported=False):
        output = StringIO()
        tool = 'dcatpfi-registry' if registry else 'dcat'
        with redirect_stdout(output), redirect_stderr(output), patch.object(sys, 'argv', [tool, *args]):
            actual = service_entry.run(registry)
        text = output.getvalue()
        self.assertEqual(actual, rc, (args, text[:350]))
        self.assertNotIn('未知 B.3', text)
        if exported:
            return json.loads(text)
        self.assertIn('JSON_FILE=', text)
        receipt = json.loads(Path(text.split('JSON_FILE=')[-1].strip()).read_bytes())
        self.assertEqual(receipt['exit_code'], rc)
        if rc:
            self.assertIs(receipt['state_unchanged'], True)
        return receipt

    def assert_unavailable(self, name, reason):
        for registry in (False, True):
            for verb, action in ACTIONS.items():
                with self.subTest(name=name, registry=registry, verb=verb):
                    data = self.cli(registry, [action if registry else verb, name],
                                    0 if verb == 'show' else 4)
                    if verb == 'show':
                        self.assertFalse(data['supported'])
                        self.assertEqual(data['reason'], reason)
                        for row in data['ranks']:
                            self.assertFalse(row['value']['supported'])
                            self.assertEqual(row['value']['reason'], reason)
                            self.assertIsNone(row['value']['recipe']['consumer'])
                    elif verb == 'inject':
                        self.assertEqual(data['code'], 'SERVICE_ITEM_INAPPLICABLE')
                        self.assertEqual(data['reason'], reason)
                    else:
                        self.assertEqual(data['code'], 'B3_NAMED_ACTIVE_RECIPE_MISMATCH')
        self.controller.resolve.assert_not_awaited()
        self.assertIsNone(self.controller.current)
        self.assertEqual(self.controller.generation, 0)
        self.assertTrue(all(call.args == ('status',) for call in self.controller.rpc.await_args_list))

    def test_bf16_cross_model_and_pcp_receipts(self):
        self.connect()
        self.assert_unavailable('quant.saturation', 'INTEGER_PROJECTION_REQUIRED')
        self.assert_unavailable('attention.paged_blocksize_tiling', 'KERNEL_FIXED_BLOCK_SIZE_128')
        self.assert_unavailable('pcp.restore_padding', 'PCP_NOT_ENABLED')

    def test_pcp_partition_rejects_local_readers(self):
        self.configure('q4')
        with patch('fault_injection.b3.bindings.topology.pcp_size', return_value=2):
            self.publish()
        self.attach('kernel_override')
        self.assert_unavailable('norm.output_gain', 'PCP_LOCAL_ROWS')

    def test_invalid_owner_or_unknown_internal_request_never_reaches_resolution(self):
        self.connect()
        name = public.service_commands()['quant.saturation']['internal_name']
        payloads = (dict(name=name, owner='invalid'), dict(name='b3.unknown', owner='dcat-'+'a'*32))
        for payload in payloads:
            result = asyncio.run(self.controller.command('enable', payload))
            self.assertEqual(result['code'], 'SERVICE_RECIPE_OR_OWNER')
            self.assertTrue(result['state_unchanged'])
        self.controller.resolve.assert_not_awaited()
        self.controller.rpc.assert_not_awaited()

    def test_dense_missing_experts_use_the_manifest_reason(self):
        self.connect('muse15_bf16')
        state = declarations.catalogue(self.active.release.native_document)
        for name in ('moe.expert_overflow', 'moe.router_round'):
            reason = state[public.service_commands()[name]['internal_name']]['reason']
            self.assertTrue(reason)
            self.assert_unavailable(name, reason)

    def assert_sampler_mismatch(self, name, actual):
        for registry in (False, True):
            for verb, action in ACTIONS.items():
                data = self.cli(registry, [action if registry else verb, name], 4)
                self.assertEqual(data['code'], 'SERVICE_SAMPLER_MISMATCH')
                self.assertEqual(data['applicable_command'], actual)
        self.assertIsNone(self.controller.current)
        self.assertTrue(all(call.args == ('status',) for call in self.controller.rpc.await_args_list))

    def test_counter_rejects_exponential_on_both_entries(self):
        self.connect('v41')
        self.assert_sampler_mismatch(NOISE, COUNTER)
        self.assert_sampler_mismatch('pfi_op_exponential', COUNTER)
        for reg in (False, True):
            result = self.cli(reg, ['enable' if reg else 'inject', public.SAMPLING_COMPAT], 4)
            self.assertEqual(result['code'], 'SERVICE_SAMPLER_MISMATCH')
            self.assertEqual(result['applicable_command'], COUNTER)
            self.assertEqual(self.cli(reg, ['show', public.SAMPLING_COMPAT])['applicable_command'], COUNTER)

    def test_exponential_rejects_counter_on_both_entries(self):
        self.connect('q4', 'exponential_noise')
        self.assert_sampler_mismatch(COUNTER, NOISE)

    def test_all_canonical_and_compatibility_selectors_get_receipts(self):
        self.connect()
        self.assertEqual(len(records._CLI_COMPAT), 7)
        for reg in (False, True):
            for name in sorted(self.precision | set(records._CLI_COMPAT)):
                canonical = records.selector(name)
                with self.subTest(name=name, registry=reg):
                    data = self.cli(reg, ['show', name], 4 if canonical == NOISE else 0)
                    self.assertEqual(data['public_name'], canonical)
            for name in ('quant.saturatoin', c.BIT_COMMAND):
                data = self.cli(reg, ['enable' if reg else 'inject', name], 4)
                self.assertEqual(data['code'], 'B3_UNKNOWN_PUBLIC_NAME')

    def test_discovery_and_static_export_keep_distinct_scopes(self):
        self.connect('v41')
        allowed = {k for k, v in public.service_public_names(model=config.sampling_family()).items()
                   if v['internal_name'] in worker.scope()}
        self.assertIn(COUNTER, allowed)
        self.assertNotIn(NOISE, allowed)
        for reg in (False, True):
            self.assertEqual(set(self.cli(reg, ['list'])['public_catalogue']), allowed)
        with patch.object(export, 'installed_files', return_value=dict(version='1', sha256='a'*64)):
            paired = self.root / 'paired'
            sibling = self.root / 'sibling'
            self.cli(True, ['export-cfe', '--paired-field', '--output', str(paired)], exported=True)
            self.cli(True, ['export-cfe', '--format', 'sibling', '--output', str(sibling)], exported=True)
        fields = json.loads((paired / 'commands.json').read_bytes())['commands']
        self.assertEqual({r['public'] for r in fields}, allowed)
        self.assertEqual(len(fields), 43)
        aliases = json.loads((sibling / 'pfi_aliases.json').read_bytes())['aliases']
        self.assertEqual(len(aliases), 54)
        self.assertEqual({a['canonical'] for a in aliases if a['line'] == 'precision'}, self.precision)
        self.assertEqual((sibling / 'cfe.cnf').read_text().count('../precision_fi/dcatpfi-registry'), 162)
