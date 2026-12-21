"""Read-only .84 default export and startup receipts. No grant or server."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_install, service_paired_commands
from tools.service_release import paired_kit as build, paired_kit_check as verify
import test_paired_commands as cli
import test_paired_q4 as reference


PROFILE = verify.DEFAULT_PROFILE
LEGACY = verify.COMBINED
ENV = dict(DCAT_SERVICE_PROFILE='q4', DCAT_DEDICATED_DP='isolated-q4-2x2',
           DCAT_QSA_AXIS='acceptance', DCAT_EP_DETAIL='acceptance')


class DefaultKit(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.info = dict(sha256='b'*64, version='cpu')
        for module in (service_install, service_paired_commands):
            self.enterContext(patch.object(module, 'installed_files', return_value=self.info))
        self.directory = self.root/'exports'/PROFILE
        with patch.dict(os.environ, ENV):
            self.rows = cli.bound(None)
            service_paired_commands.export(self.directory, {r['public'] for r in self.rows})
        self.profile = build.default_profile(self.root)

    def check(self, entry=None):
        kit = dict(tasks={PROFILE:self.profile if entry is None else entry})
        return verify.check_export(self.root, kit, PROFILE, self.info)

    def test_kit_profile_does_not_become_a_selector(self):
        self.assertEqual(self.profile['environment'], ENV)
        summary = self.check()
        self.assertEqual((summary['profile_key'], summary['task_selector'], summary['task']),
                         (PROFILE, None, LEGACY))
        self.assertEqual(set(summary['public']), {'quant.saturation', 'quant.activation_requant',
                                                   'projection.input_buffer_swap'})
        self.assertEqual(summary['actions'], 9)
        self.assertFalse(summary['field_elf_proven'] or summary['qualification_granted'])
        self.assertEqual(len(build.table({PROFILE:self.profile}).decode('utf-8-sig').splitlines()), 4)
        self.assertFalse(any(k.startswith('DCAT_') for k in os.environ))
        for entry in self.profile['records']:
            self.assertEqual(entry['target_filter'], {})
            self.assertIsNone(entry['field_authority'])
            self.assertIsNone(entry['actual_84'])
            self.assertFalse(entry['blue'])
        altered = deepcopy(self.profile)
        altered['records'][0]['field_authority'] = 'fake'
        with self.assertRaisesRegex(ValueError, 'NO_GRANT'):
            self.check(altered)

    def test_explicit_combined_and_local_profiles_do_not_replace_default(self):
        for task in (LEGACY, 'q4-dp-queries', 'q4-ep-stack'):
            with patch.dict(os.environ, cli.environment(task)):
                old = cli.bound(task)
            with self.assertRaisesRegex(ValueError, 'COMBINED_PROFILE_SCOPE'):
                build.environment(PROFILE, old)
            env = build.environment(task, old)
            self.assertEqual(env['DCAT_DEDICATED_TASK'], task)
            self.assertEqual('DCAT_QSA_AXIS' in env, task == 'q4-dp-queries')
            self.assertEqual('DCAT_EP_DETAIL' in env, task == 'q4-ep-stack')
            if task == LEGACY:
                self.assertEqual([r['rows'] for r in old], [[9]])
        with self.assertRaisesRegex(ValueError, 'COMBINED_PROFILE_SCOPE'):
            build.environment(LEGACY, self.rows)
        for changes in (dict(rows=[11,20]), dict(recovery='RESTART_REQUIRED'),
                        dict(target_filter=dict(layers='3')), dict(task='q4-dp-queries')):
            bad = [dict(self.rows[0], **changes), *self.rows[1:]]
            with self.assertRaisesRegex(ValueError, 'COMBINED_PROFILE_SCOPE'):
                build.environment(PROFILE, bad)

    def test_require_both_observers_no_inherited_selector_or_authority(self):
        for field in ENV:
            env = dict(ENV)
            del env[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'DIRTY_TASK'):
                self.check(dict(self.profile, environment=env))
        for changes in (dict(DCAT_DEDICATED_TASK=''), dict(DCAT_DEDICATED_TASK=LEGACY),
                        dict(DCAT_DEDICATED_DP='isolated-q4-2x1'), dict(DCAT_SERVICE_TRIAL_FILE='fake'),
                        dict(DCAT_DP_WEIGHT_LAYERS='3'), dict(DCAT_DEDICATED_RECOVERY='RESTART_REQUIRED')):
            with self.assertRaisesRegex(ValueError, 'DIRTY_TASK'):
                self.check(dict(self.profile, environment=dict(ENV, **changes)))
            with patch.dict(os.environ, changes):
                with self.assertRaisesRegex(ValueError, 'DIRTY_TASK'):
                    self.check()
                self.assertEqual(dict(os.environ), changes)
        data = self.directory/'paired.cfe'
        data.write_bytes(data.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'FIELD_CFE_IDENTITY'):
            self.check()
        self.assertFalse(any(k.startswith('DCAT_') for k in os.environ))


class DefaultRoster(unittest.IsolatedAsyncioTestCase):
    async def test_actual_service_counts_and_per_name_discovery(self):
        fixture = reference.Deployment()
        await fixture.asyncSetUp()
        self.addCleanup(fixture.doCleanups)
        with patch.dict(os.environ, ENV, clear=True):
            rows = cli.bound(None)
        view, = fixture.apis
        for worker in view['sites']:
            worker['sites'] = {r['internal']:dict(reason='UNVERIFIED') for r in rows}
        def inspect(snapshot):
            return verify.census(snapshot, PROFILE, run=fixture.run_id, records=rows,
                                 installed='b'*64, expected=fixture.expected)
        result = inspect(view)
        self.assertEqual((result['api_count'], len(result['tp']), len(result['ep'])), (1,2,4))
        self.assertEqual([len(tp) for tp in result['tp']], [2,2])
        self.assertEqual(result['members'], result['tp'][0]+result['tp'][1])
        self.assertFalse(result['live_identity_checked'] or result['consumption_proven']
                         or result['recovery_proven'])
        self.assertEqual(set(result['candidates']), {r['public'] for r in rows})
        for group in result['candidates'].values():
            self.assertTrue(all(not v['has_witness'] for v in group))
        for field in ('api', 'rank', 'alias', 'dp'):
            bad = deepcopy(view)
            if field == 'api':
                bad['frontend']['api_count'] = 2
            if field == 'rank':
                bad['sites'].pop()
            if field == 'alias':
                del bad['sites'][-1]['sites'][rows[0]['internal']]
            if field == 'dp':
                bad['identity'][0]['replica']['dp'].reverse()
            with self.subTest(field=field), self.assertRaises(ValueError):
                inspect(bad)
