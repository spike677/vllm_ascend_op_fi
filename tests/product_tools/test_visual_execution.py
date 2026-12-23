"""Single API, two engines and four simulated Visual Workers with one release.
The wheel supplies the catalog, controller, transaction, hooks and both CLIs.
The CPU transport and lightweight visual tower cannot attest field deployment.
"""
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch
from dcatpfi_tools import b3_cli, b3_registry
from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.records import section
from dcatpfi_tools.service_discovery import snapshot
from fault_injection.b3.service_catalogue import PATCH_NAMES
from tools.service_validation import paired_images
import test_declared_service as declared
from test_dedicated_wide import TwoEngines, Q, control, in_process, ReplicaDiscovery, merge_views


class Images(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)
        source = declared.Declared()
        self.addCleanup(source.doCleanups)
        source.setUp()
        selection = source.select(source.doc)
        self.assertNotIn('DCAT_DEDICATED_TASK', os.environ)
        self.sim = sim = TwoEngines(Q, None, release=selection.receipt)
        self.root = root = source.dir
        self.grant = root/'trial-grant.json'
        self.enterContext(patch.dict(os.environ, DCAT_DISCOVERY_RUN_ID=sim.pair.census['run'],
                                     DCAT_SERVICE_TRIAL_FILE=str(self.grant),
                                     DCAT_B3_OPERATIONS=str(root/'ops')))
        os.environ.pop('DCAT_CAPABILITY_DEPLOYMENT', None)
        self.enterContext(patch.object(control, 'lease', in_process))
        self.enterContext(patch('fault_injection.b3.service_worker.software', return_value={'sha256':'b'*64}))
        local = ReplicaDiscovery(sim, sim.args)
        asyncio.run(local.start())
        view = json.loads(json.dumps(asyncio.run(snapshot(local, list(PATCH_NAMES), phase='startup'))))
        census = merge_views([view])
        control.save(root/'open', dict(run=census['run']))
        self.gate = gate = NS(root=root, local=local, index=0, confirm=sim.confirm, quarantined=False,
                              inflight=0, completed=0)
        gate.abort = lambda error: setattr(gate, 'quarantined', True)
        self.ctrl = control.PairedControl(gate, census)
        self.assertEqual(census['api_count'], 1)
        self.assertEqual(self.ctrl.owners.tp, Q)
        self.assertEqual(self.ctrl.model_release, selection.receipt)
        self.table = {v['internal_name']:k for k,v in service_public_names(model='q4').items()
                      if v['internal_name'] in PATCH_NAMES}
        self.assertEqual(set(self.table), set(PATCH_NAMES))
        self.cycles = []

    def grant_only(self, name):
        row = {str(r):s['witness'] for r,s in self.sim.sites.items()}
        body = dict(scope='isolated-development', boots=self.ctrl.boots,
                    expires=int(time.time())+600, targets={name:row})
        self.grant.write_text(json.dumps(body), encoding='utf-8')
        self.grant.chmod(0o400)
        self.addCleanup(self.remove_grant)

    def remove_grant(self):
        if self.grant.exists():
            self.grant.chmod(0o600)
            self.grant.unlink()

    def command(self, name, registry, stage, expected=0):
        public = self.table[name]
        cli = b3_registry if registry else b3_cli
        verb = ('enable', 'status', 'disable') if registry else ('inject', 'query', 'clean')
        argv = [verb[stage], section(public) if registry else public]
        output = StringIO()
        def rpc(action, payload):
            return json.loads(json.dumps(asyncio.run(self.ctrl.command(action, payload))))
        with redirect_stdout(output):
            code = cli.main(argv, names=set(self.table.values()), transport=rpc)
        self.assertEqual(code, expected, output.getvalue()[-350:])
        file, = [t[10:] for t in output.getvalue().splitlines() if t.startswith('JSON_FILE=')]
        result = json.loads(Path(file).read_bytes())
        self.assertEqual(result['public_name'], public)
        self.assertFalse(result.get('qualification_granted', False))
        return result

    def test_wrong_operation_never_pauses(self):
        self.grant_only(PATCH_NAMES[0])
        self.command(PATCH_NAMES[1], False, 0, expected=4)
        self.assertNotIn('pause_generation', self.sim.log)
        self.assertFalse(self.gate.quarantined or self.ctrl.current)

    def test_last_member_refusal_rolls_back(self):
        name = PATCH_NAMES[1]
        self.grant_only(name)
        self.sim.fault = 'applied'
        opened = self.command(name, True, 0, expected=4)
        self.assertEqual(opened['outcome'], 'rolled_back')
        self.assertTrue(opened['recovery_proven'])
        self.assertEqual(opened['evidence']['first_refusal']['rank'], self.sim.last)
        self.assertTrue(all(b.audit()['idle_audit'] for b in self.sim.pair.modules.values()))
        self.assertFalse(self.gate.quarantined or self.ctrl.current)

    def test_bad_clean_audit_stays_closed(self):
        name = PATCH_NAMES[-1]
        self.grant_only(name)
        self.command(name, False, 0)
        self.remove_grant()
        self.sim.fault = 'audit'
        closed = self.command(name, False, 2, expected=5)
        self.assertTrue(closed['recovery_required'] and self.gate.quarantined)
        self.assertFalse((self.root/'open').exists())

    def test_all_visual_entries(self):
        keys=set()
        for mechanism in PATCH_NAMES:
            for registry in (False, True):
                with self.subTest(mechanism=mechanism, registry=registry):
                    self.grant_only(mechanism)
                    opened=self.command(mechanism, registry, 0)
                    key=opened['active_key']
                    self.assertEqual(key['name'],mechanism)
                    self.assertNotIn(key['key'][2], keys)
                    keys.add(key['key'][2])
                    self.remove_grant()
                    self.image_waves(mechanism, registry, key)
                    self.assertTrue(all(b.audit()['bytes_verified'] for b in self.sim.pair.modules.values()))
                    self.assertTrue((self.root/'open').exists())
                    self.assertFalse(self.gate.quarantined or self.sim.paused or self.ctrl.current)
        self.assertEqual(len(keys),2*len(PATCH_NAMES))
        self.assertEqual(self.sim.log.count('reset_encoder_cache'), 2*len(keys))
        self.assertEqual(self.sim.log.count('reset_prefix_cache'), 2*len(keys))

    @torch.inference_mode()
    def image_waves(self, mechanism, registry, key):
        owners=self.ctrl.owners
        snapshots, witnesses = {}, []
        samples = paired_images.waves('visual')
        for step, (wave, split) in enumerate(zip(samples, ((2, 0), (0, 2), (1, 2)), strict=True)):
            self.assertEqual(sum(split), len(wave))
            for engine, (members, n) in enumerate(zip(owners.tp, split, strict=True)):
                if not n:
                    continue
                x = torch.linspace(-2, 2, n*4*512).reshape(n*4, 1, 2, 16, 16) + (2*step+engine)/13
                grid = [[1, 2, 2] for _ in range(n)]
                for rank in members:
                    model = self.sim.pair.modules[rank].runner.model
                    # Direct tower call stays outside the active request.
                    baseline = model.visual(x, grid)
                    self.assertFalse(torch.equal(model._process_image_input(x, grid), baseline))
                    witnesses.append((model, x, grid, baseline))
            query = self.command(mechanism, registry, 1)
            self.assertEqual(query['active_key'],key)
            snapshots[f'v-query-{step}'] = query
        result = paired_images.image_reads(snapshots.__getitem__, 'v', samples, owners, mechanism)
        self.assertTrue(result['each_engine_read'])
        self.assertFalse(result['per_request_attribution'])
        self.assertEqual([[g['images'] for g in wave] for wave in result['waves']],
                         [[2, 0], [0, 2], [1, 2]])
        self.assertTrue(self.command(mechanism, registry, 2)['recovery_proven'])
        for model, x, grid, expected in witnesses:
            self.assertTrue(torch.equal(model._process_image_input(x, grid), expected))
        self.cycles.append(dict(name=self.table[mechanism], internal=mechanism, generation=key['key'][2],
                                program='dcatpfi-registry' if registry else 'dcat', waves=result['waves'],
                                restored_calls=len(witnesses)))
