"""Row 9 command boundaries on CPU. Startup evidence is never a grant."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_combined_scope as bindings
import test_paired_commands as cli
from dcatpfi_tools import service_combined as combined


TASKS = ('q4-dp-queries', 'q4-ep-stack')


def command(argv):
    code, text = cli.invoke(argv)
    path, = [line[10:] for line in text.splitlines() if line.startswith('JSON_FILE=')]
    data = json.loads(Path(path).read_bytes())
    assert data['exit_code'] == code
    return data, text


class CombinedCommands(unittest.TestCase):
    def setUp(self):
        fixture = cli.Commands()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.view = fixture.view
        self.enterContext(patch.object(cli.dedicated, 'permit', side_effect=AssertionError('write grant')))

    def combined_report(self):
        # Exercise capture at the Worker boundary using the existing CPU inventories.
        fixture = bindings.Combined()
        self.addCleanup(fixture.doCleanups)
        fixture.build()
        reports = []
        for i, (linear, expert) in enumerate(fixture.pairs):
            primary = expert if i % 2 else linear
            worker = NS(_dcat_producers=primary)
            with patch.object(combined, 'bind', return_value=combined.Pair(linear, expert)) as bind:
                reports.append(combined.startup(worker))
                self.assertIs(combined.startup(worker), reports[-1])
                bind.assert_called_once_with(primary)
        return combined.assess(reports, fixture.owners, fixture.ids)

    def check_commands(self, ctl, task, reason, missing):
        item, = [x for x in cli.bound(task) if x['internal'] == combined.saturation()]
        other_task, = [other for other in TASKS if other != task]
        with patch.dict(os.environ, cli.environment(other_task)):
            other, = [x for x in cli.bound(other_task) if x['internal'] == item['internal']]
        self.assertNotEqual(other['target_filter'], item['target_filter'])
        summary = ctl.combined_startup
        self.assertEqual(summary['name'], item['internal'])
        self.assertEqual(summary['reason'], reason)
        self.assertIn(missing, [x['reason'] for x in summary['missing']])
        self.assertEqual(summary['declared'], 'all_applicable_positions')
        for key in ('calls_observed', 'executable', 'qualification_granted'):
            self.assertIs(summary[key], False)
        ctl.gate.quarantined = False
        ctl.gate.inflight = 0

        def request(action, payload):
            return asyncio.run(ctl.command(action, payload))

        with patch.object(cli.service_socket, 'call', request):
            # Scope refusal must happen before selection, even with a valid local task.
            with patch.object(ctl, 'resolve', side_effect=AssertionError('silent local fallback')):
                for entry in ('dcat', 'registry'):
                    argv = item[entry]['enable']
                    refused, text = command(argv[:3])
                    self.assertEqual((refused['exit_code'], refused['code']), (4, reason))
                    self.assertTrue(refused['state_unchanged'])
                    self.assertEqual(refused['combined_startup'], summary)
                    self.assertIn(missing, text)
                    wrong = cli.call(other[entry]['enable'])
                    self.assertEqual(wrong['exit_code'], 4)
                    self.assertEqual(wrong['required_filter'], item['target_filter'])
                    self.assertNotIn('combined_startup', wrong)
            # Correct explicit selection still has to pass the original admission checks.
            with patch.object(ctl, 'resolve', return_value={item['internal']: dict(reason='NO_LOCAL_GRANT')}) as resolve:
                for entry in ('dcat', 'registry'):
                    local = cli.call(item[entry]['enable'])
                    self.assertEqual((local['exit_code'], local['code'], local['reason']),
                                     (4, 'SERVICE_ITEM_INAPPLICABLE', 'NO_LOCAL_GRANT'))
                    self.assertNotIn('combined_startup', local)
                    resolve.assert_awaited_once_with([item['internal']])
                    resolve.reset_mock()
            self.assertIsNone(ctl.current)
            self.assertEqual(ctl.generation, 0)

    def test_incomplete_fused_source_and_catalogue(self):
        summary = self.combined_report()
        for task in TASKS:
            with self.subTest(task=task), patch.dict(os.environ, cli.environment(task)):
                ctl = cli.point(self.view)
                # Only the scrubbed summary crosses from the CPU binding fixture.
                ctl.combined_startup = summary
                self.check_commands(ctl, task, 'COMBINED_SOURCE_INCOMPLETE', 'FUSED_SOURCE_UNEXPOSED')

                async def rpc(op, *, names):
                    self.assertEqual(op, 'resolve')
                    return [dict(rank=r, sites={n: dict(reason='SERVICE_READ_ONLY') for n in names})
                            for r in ctl.members]

                def request(op, payload):
                    return asyncio.run(ctl.command(op, payload))

                with patch.object(ctl, 'rpc', rpc), patch.object(cli.service_socket, 'call', request):
                    other = next(x['public'] for x in cli.bound(task) if x['internal'] != summary['name'])
                    shown, text = command(['dcat', 'show', 'quant.saturation'])
                    self.assertEqual(shown['exit_code'], 0)
                    self.assertEqual(shown['combined_startup'], summary)
                    self.assertIn('FUSED_SOURCE_UNEXPOSED', text)
                    self.assertIn('全位置注入未开放', text)
                    unrelated, text = command(['dcat', 'show', other])
                    self.assertEqual(unrelated['exit_code'], 0)
                    self.assertNotIn('combined_startup', unrelated)
                    self.assertNotIn('FUSED_SOURCE_UNEXPOSED', text)
                    listing = cli.call(['dcat', 'list'])
                    self.assertEqual(listing['exit_code'], 0)
                    self.assertEqual(listing['combined_startup'], summary)
                    self.assertEqual(listing['sites'][summary['name']], shown['sites'][summary['name']])
                    included = cli.call(['dcat', 'list', '--row', '9'])
                    self.assertEqual(included['combined_startup'], summary)
                    filtered = cli.call(['dcat', 'list', '--row', '10'])
                    self.assertEqual(filtered['exit_code'], 0)
                    self.assertNotIn('quant.saturation', filtered['public_catalogue'])
                    self.assertNotIn('combined_startup', filtered.keys())

    def test_one_worker_without_companion_evidence(self):
        with patch.dict(os.environ, cli.environment(TASKS[0])):
            engine = cli.paired.Service()
            engine.args.port = self.view.entry.port

            def partial(rows):
                for group in rows:
                    for row in group:
                        row['combined_startup'] = dict(rank=row['rank'], boot=row['boot'])
                del rows[0][0]['combined_startup']
                return rows

            engine.mutate = partial
            local = cli.paired.ReplicaDiscovery(engine, engine.args)
            with patch('fault_injection.b3.service_worker.software', return_value=dict(sha256='b'*64)):
                asyncio.run(local.start())
            for member, report in zip(local.members, local.combined_startup, strict=True):
                if report is not None:
                    self.assertEqual(report['rank'], member)
            self.assertEqual(local.combined_startup.count(None), 1)
            census = self.view.check(self.view.apis)
            ctl = cli.dedicated.PairedControl(NS(index=0, local=local), census)
            self.check_commands(ctl, TASKS[0], 'COMBINED_BINDING_INCOMPLETE',
                                'PROJECTION_EVENT_COMBINED_MEMBERS')
