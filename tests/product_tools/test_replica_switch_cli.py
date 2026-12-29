"""Installed CLI grammar to an in-memory, CPU-only paired engine fixture.

No socket, deployment grant, EngineCore, service registration or NPU. The live
multi-engine controller must still reject an ordinary client in this build.
"""
import asyncio
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools import b3_cli, b3_registry
from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.records import section
from dcatpfi_tools.service_control import Controller
from fault_injection.b3.service_catalogue import PATCH_CAST
from test_replica_switch import Pair


def fixture(action, owner, modules=None, refusal=None):
    pair = Pair(action=action, modules=modules, refusal=refusal)
    pair.ctx = replace(pair.ctx, owner=owner)

    def set_context(obj):
        if type(obj) is dict:
            if 'owner' in obj:
                obj['owner'] = owner
            if 'operation' in obj:
                obj['operation'] = 'simulated-'+action
            for value in obj.values():
                set_context(value)
        elif type(obj) is list:
            for item in obj:
                set_context(item)

    set_context(pair.trace)
    set_context(pair.client)
    return pair


class CommandGrammar(unittest.TestCase):
    def test_installed_dispatch_uses_the_same_binding_key(self):
        public, = [k for k,v in service_public_names().items() if v['internal_name'] == PATCH_CAST]
        self.assertIn('mechanism = '+public, b3_registry.cfe_text({public}))
        for cli, verbs, name in ((b3_cli, ('inject','query','clean'), public),
                                 (b3_registry, ('enable','status','disable'), section(public))):
            pair, current, seen = None, None, []

            def transport(action, payload):
                nonlocal pair, current
                seen.append(action)
                if action == 'status':
                    result = []
                    for rank, binding in pair.modules.items():
                        self.assertEqual(list(binding.key), current['key'])
                        counts = binding.snapshot()['attempts']
                        result.append(dict(rank=rank, ok=True, value=dict(owner=current['owner'],
                            recipe=dict(name=PATCH_CAST), targets=[dict(applied=counts['hits'],failed=0)])))
                    return dict(exit_code=0, ranks=result, active_key=current)
                if action == 'enable':
                    self.assertIsNone(current)
                    self.assertEqual(payload['name'], PATCH_CAST)
                    self.assertRegex(payload['owner'], r'^dcat-[0-9a-f]{32}$')
                    pair = fixture('enable',payload['owner'])
                    tx = pair.transaction()
                    current = dict(name=PATCH_CAST, site=tx.site, owner=tx.ctx.owner, key=list(tx.key))
                else:
                    self.assertEqual(action, 'clean')
                    self.assertEqual(payload, {'expected':current})
                    pair = fixture('disable',current['owner'],pair.modules)
                    tx = pair.transaction()
                    self.assertEqual(list(tx.key),current['key'])
                return asyncio.run(tx.run(pair))

            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                    'DCAT_CAPABILITY_DEPLOYMENT':'', 'DCAT_B3_OPERATIONS':tmp}):
                def execute(verb):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        status = cli.main([verb,name], names={public}, transport=transport)
                    self.assertEqual(status,0,buf.getvalue())
                    [file] = [s[10:] for s in buf.getvalue().splitlines() if s.startswith('JSON_FILE=')]
                    result = json.loads(Path(file).read_bytes())
                    self.assertEqual(result['public_name'],public)
                    return result

                self.assertFalse(execute(verbs[0])['qualification_granted'])
                with torch.inference_mode():
                    inputs = torch.linspace(-2,2,4*512).reshape(4,1,2,16,16)
                    for worker in pair.modules.values():
                        for _ in range(2):
                            worker.runner.model._process_image_input(inputs,[[1,1,2],[1,1,2]])
                        self.assertGreaterEqual(worker.snapshot()['readers'],2)
                query = execute(verbs[1])
                self.assertEqual([r['value']['targets'][0]['applied'] for r in query['ranks']], [2,2])
                self.assertTrue(execute(verbs[2])['recovery_proven'])
                self.assertEqual(seen, ['enable','status','status','clean'])
                self.assertTrue(all(w.audit()['idle_audit'] for w in pair.modules.values()))

    @staticmethod
    def snapshot(name=PATCH_CAST, owner='one', generation=7):
        ranks=(6,2,9,4)
        return dict(exit_code=0,service='run',identity=[dict(rank=r) for r in ranks],
                    active_key=dict(name=name,owner=owner,key=['run',owner,generation,name]),
                    ranks=[dict(rank=r,ok=True,value=dict(owner=owner,recipe=dict(name=name)))
                           for r in ranks])

    def test_named_query_cannot_return_a_later_binding(self):
        first=self.snapshot()
        for name in (PATCH_CAST,'another-recipe'):
            later=self.snapshot(name,'two',8)
            seen=[]
            def transport(action,payload):
                seen.append((action,payload))
                return first if len(seen)==1 else later
            reply=b3_cli.execute(b3_cli.parse(['query',PATCH_CAST]),transport)
            self.assertIs(reply,first)
            self.assertEqual(seen,[('status',{})])
            # A subsequent query sees the new snapshot independently.
            result=b3_cli.execute(b3_cli.parse(['query',PATCH_CAST]),transport)
            if name==PATCH_CAST:
                self.assertIs(result,later)
            else:
                self.assertEqual(result['code'],'B3_NAMED_ACTIVE_RECIPE_MISMATCH')
            self.assertEqual(len(seen),2)

    def test_named_status_requires_one_owner_and_ordered_group(self):
        for change in (lambda s:s['ranks'].pop(),
                       lambda s:s['ranks'].reverse(),
                       lambda s:s['ranks'][-1].update(rank=6),
                       lambda s:s['ranks'][-1].update(ok=False),
                       lambda s:s['ranks'][-1]['value'].update(owner=None),
                       lambda s:s['ranks'][-1]['value'].update(owner='two'),
                       lambda s:s['active_key'].update(name='other'),
                       lambda s:s['active_key']['key'].__setitem__(1,'two'),
                       lambda s:s.pop('active_key'),
                       lambda s:s.pop('identity')):
            snapshot=self.snapshot()
            change(snapshot)
            reply=b3_cli.execute(b3_cli.parse(['query',PATCH_CAST]),lambda *_:snapshot)
            self.assertEqual(reply['exit_code'],5)
            self.assertTrue(reply['status_unknown'])

    def test_both_clients_reject_crossed_persistent_keys_before_clean(self):
        from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES, persistent_spec
        names = {persistent_spec(n).public for n in PERSISTENT_NAMES}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'DCAT_CAPABILITY_DEPLOYMENT': '', 'DCAT_B3_OPERATIONS': tmp}):
            for name in PERSISTENT_NAMES:
                public = persistent_spec(name).public
                other, = (n for n in PERSISTENT_NAMES if n != name)
                for client, verb in ((b3_cli,'clean'), (b3_registry,'disable'),
                                     (b3_cli,'query'), (b3_registry,'status')):
                    for change in (lambda s: s['active_key'].update(name=other),
                                   lambda s: s['active_key']['key'].__setitem__(3,other),
                                   lambda s: s['active_key']['key'].__setitem__(2,0),
                                   lambda s: s['ranks'].pop(),
                                   lambda s: s['ranks'][2]['value'].update(owner='former'),
                                   lambda s: s['ranks'][0]['value']['recipe'].update(execution_scope='joint_scales'),
                                   lambda s: s['ranks'][1]['value']['recipe'].update(counts_as_online_clean=True),
                                   lambda s: s['ranks'][3]['value']['recipe'].pop('recovery')):
                        snapshot = self.snapshot(name)
                        for member in snapshot['ranks']:
                            member['value']['recipe'].update(recovery='RESTART_REQUIRED',
                                                          counts_as_online_clean=False,
                                                          execution_scope='all_routed_w4_only')
                        change(snapshot)
                        calls = []
                        def transport(action, payload):
                            calls.append(action)
                            self.assertEqual((action,payload), ('status',{}))
                            return snapshot
                        with self.subTest(verb=verb, name=name), redirect_stdout(io.StringIO()):
                            self.assertEqual(client.main([verb,public],names=names,transport=transport),5)
                            self.assertEqual(calls, ['status'])

    def test_report_counts_only_missing_w2_paths_across_replicas(self):
        gaps = [dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED', paths=paths)
                for paths in (['first','second'],['second','third'])]
        for verb in ('show','inject','query','clean'):
            result = dict(ledger_view=[], combined_startup=dict(
                execution_scope='bound_visible_producers', missing=gaps),
                combined=dict(effective_tokens=1, members=[], missing=gaps))
            lines = b3_cli.render(SimpleNamespace(verb=verb),result)
            self.assertIn('3 处 FUSED_SOURCE_UNEXPOSED', ' '.join(lines))

    def test_clean_does_not_follow_an_intervening_reopen(self):
        before=self.snapshot()
        after=self.snapshot(generation=8)
        seen=[]
        def transport(action,payload):
            seen.append(action)
            if action=='status':
                return before
            self.assertEqual(payload,{'expected':before['active_key']})
            self.assertNotEqual(payload['expected'],after['active_key'])
            return dict(exit_code=4,code='SERVICE_CLEAN_GENERATION_MISMATCH')
        result=b3_cli.execute(b3_cli.parse(['clean',PATCH_CAST]),transport)
        self.assertEqual(result['code'],'SERVICE_CLEAN_GENERATION_MISMATCH')
        self.assertEqual(seen,['status','clean'])

    def test_discovery_does_not_open_the_live_controller(self):
        engine = SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=
                SimpleNamespace(tensor_parallel_size=1,data_parallel_size=2)))
        with self.assertRaisesRegex(RuntimeError,'SERVICE_MULTIPLE_ENGINES_UNPROVEN'):
            Controller(engine)
