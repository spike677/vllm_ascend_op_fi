"""Read-only mode never delegates a command to a transition stage."""
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch

from dcatpfi_tools import service_discovery as view
from dcatpfi_tools.service_control import Controller


class Engine:
    members = (9, 6, 5, 7, 3, 11, 8, 0)
    vllm_config = NS(parallel_config=NS(tensor_parallel_size=8))

    def __init__(self, problem=None):
        self.commands = []
        self.problem = problem

    async def collective_rpc(self, method, args, timeout):
        assert method == 'dcat_service' and args[0] in view.ALLOWED
        op, payload = args
        self.commands.append(op)
        replies = []
        for k in reversed(self.members):
            boot = str(k)
            row = dict(rank=k, boot=boot, ok=True)
            if op == 'identity':
                row['identity'] = dict(rank=k, tp=list(self.members), ep=list(self.members),
                    boot=boot, eager=True, profile='q4', prefix=True, capacity=8,
                    async_scheduling=True, plugin=False, measure=False, software={'sha256':'a'})
            elif op == 'resolve':
                site = dict(reason='ValueError SERVICE_READ_ONLY')
                if k==0 and self.problem=='permit':
                    site['permit']='x'
                row['sites']={n:site for n in payload['names']}
            elif op == 'status':
                row.update(binding=None,report=dict(idle=True,pins=0),trace=None)
                if k==0:
                    if self.problem=='missing':
                        continue
                    if self.problem=='changed':
                        row['boot']='different'
                    if self.problem=='busy':
                        row['binding']={'still':'active'}
                    if self.problem=='refused':
                        row['ok']=False
            replies.append(row)
        return replies


class ReadOnlyTests(unittest.IsolatedAsyncioTestCase):
    def test_unarmed(self):
        env=dict(DCAT_SERVICE_PROFILE='q4',VLLM_PLUGINS='ascend')
        view.environment(env)
        for k,v in [('DCAT_SERVICE_TRIAL_FILE','anything'),('DCAT_SERVICE_ENABLED','1'),
                    ('DCAT_SERVICE_MEASURE','isolated'),('DCAT_SERVICE_SOCKET','/tmp/x'),
                    ('VLLM_SERVER_DEV_MODE','1'),('VLLM_PLUGINS','ascend,dcatpfi_service'),
                    ('VLLM_PLUGINS','')]:
            with self.assertRaises(ValueError):
                view.environment(dict(env, **{k:v}))

    def test_write_denied_before_framework_import(self):
        worker = view.ReadOnlyWorker()
        for stage,data in [('drained',{}),('applied',{}),('identity',{'stamp':{}}),
                           ('status',{'name':'x','boots':{}}),('encoder_state',{})]:
            with self.assertRaisesRegex(ValueError,'OPERATION'):
                worker.dcat_service(stage,data)

    def test_duplicated_admin_and_dp(self):
        args=NS(middleware=[view.MIDDLEWARE],enforce_eager=True,
                worker_extension_cls=view.WORKER,data_parallel_size=1,pipeline_parallel_size=1)
        view.validate(args)
        args.data_parallel_size=2
        with self.assertRaisesRegex(ValueError,'GROUP'):
            view.validate(args)
        args.data_parallel_size=1
        args.middleware.append('dcatpfi_tools.service_native.Middleware')
        with self.assertRaisesRegex(ValueError,'ENTRIES'):
            view.validate(args)

    @patch('dcatpfi_tools.service_control.software',return_value={'sha256':'a'})
    async def test_order_and_refusals(self, software):
        for p in [None,'missing','changed','busy','refused','permit']:
            engine=Engine(p)
            client=Controller(engine)
            await client.start()
            if p:
                with self.subTest(p=p), self.assertRaises((RuntimeError,ValueError)):
                    await view.snapshot(client,['x'])
                continue
            result=await view.snapshot(client,['x'])
            self.assertEqual([x['rank'] for x in result['sites']],list(engine.members))
            self.assertEqual(engine.commands,['identity','resolve','status'])
            self.assertFalse(result['calls_observed'] or result['qualification_granted'])

    @patch('dcatpfi_tools.service_control.software',return_value={'sha256':'a'})
    @patch.object(view, 'unarmed')
    async def test_live_final_uses_existing_boot_and_has_no_write_path(self, unarmed, software):
        import json
        for problem in [None, 'missing', 'changed', 'busy', 'request']:
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as root:
                path=Path(root).resolve()
                engine=Engine()
                ctl=Controller(engine)
                await ctl.start()
                view.save(path, 'startup', await view.snapshot(ctl, ['x']))
                engine.problem=problem
                marker=view.final_request(path)
                marker.write_bytes(b'forbidden' if problem=='request' else b'')
                await view.before_stop(path, ctl, ['x'])
                final=json.loads((path/'discovery-final.json').read_bytes())
                if problem:
                    self.assertIn('error', final)
                else:
                    self.assertEqual(final['phase'],'before_stop')
                    self.assertFalse(final['bindings'])
                    self.assertEqual(engine.commands,['identity','resolve','status','resolve','status'])
                self.assertFalse(final['qualification_granted'])
                self.assertLessEqual(set(engine.commands),set(view.ALLOWED))

    async def test_native_shutdown_after_engine_exit_cannot_replace_live_receipt(self):
        import asyncio
        import json

        with tempfile.TemporaryDirectory() as root:
            folder=Path(root).resolve()
            view.save(folder,'startup',{'boot':'first'})
            receipt=dict(bindings=False,qualification_granted=False)
            sent=[]
            async def app(scope, receive, send):
                await send({'type':'lifespan.startup.complete'})
                self.assertEqual((await receive())['type'],'lifespan.shutdown')
                await send({'type':'lifespan.shutdown.complete'})
            async def receive():
                view.final_request(folder).touch()
                for _ in range(50):
                    if (folder/'discovery-final.json').exists():
                        return {'type':'lifespan.shutdown'}
                    await asyncio.sleep(0.02)
                self.fail('No live receipt')
            async def send(event):
                sent.append(event['type'])
            with patch.dict(os.environ,DCAT_DISCOVERY_FINAL='before_stop'), \
                    patch.object(view,'discover',return_value=(folder,None,('x',))), \
                    patch.object(view,'unarmed'), patch.object(view,'snapshot',return_value=receipt) as read:
                await view.Discovery(app)({'type':'lifespan','app':object()},receive,send)
                self.assertEqual(read.await_count,1)
            self.assertEqual(sent,['lifespan.startup.complete','lifespan.shutdown.complete'])
            self.assertFalse((folder/'discovery-shutdown.json').exists())
            self.assertEqual(json.loads((folder/'discovery-final.json').read_bytes())['phase'],'before_stop')

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t).resolve()
            view.save(folder,'startup',{'a':1})
            with self.assertRaises(FileExistsError):
                view.save(folder,'startup',{'a':2})
