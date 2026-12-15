import asyncio
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from dcatpfi_tools import service_native as native
from dcatpfi_tools import service_socket as uds


class PluginCases(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'DCAT_SERVICE_ENABLED':'1', 'DCAT_SERVICE_PROFILE':'q4-tp2'},clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.pid=patch.object(native,'_registered',os.getpid())
        self.pid.start()
        self.addCleanup(self.pid.stop)

    def test_disabled(self):
        os.environ.pop('DCAT_SERVICE_ENABLED')
        with patch.object(native.metadata,'entry_points',side_effect=AssertionError):
            native.register()
        with self.assertRaisesRegex(RuntimeError,'PLUGIN_NOT_LOADED'):
            native.plugin_ready()

    def test_duplicate_plugin(self):
        entry=NS(value=native.__name__+':register')
        for matches in ([], [entry,entry], [NS(value='other')]):
            with patch.object(native.metadata,'entry_points',return_value=matches):
                with self.assertRaisesRegex(RuntimeError,'COLLISION'):
                    native.register()

    def test_server_identities(self):
        from fault_injection.b3.service_profiles import QWEN4_VLLM_VERSION
        args=NS(worker_extension_cls=native.WORKER,enforce_eager=True,api_server_count=1,
                tensor_parallel_size=2,middleware=['existing.middleware',native.MIDDLEWARE])
        with patch.object(native.metadata,'version',return_value=QWEN4_VLLM_VERSION):
            native.validate(args)
            for change in (dict(worker_extension_cls='foreign'),dict(enforce_eager=False),
                           dict(middleware=[native.MIDDLEWARE]*2),dict(api_server_count=2),
                           dict(middleware=[]),dict(data_parallel_size=2),dict(tensor_parallel_size=8)):
                with self.assertRaises(RuntimeError):
                    native.validate(NS(**{**vars(args),**change}))
            with patch.dict(os.environ, {'DCAT_B3_URL':'http://127.0.0.1:18949'}):
                with self.assertRaisesRegex(RuntimeError,'CONFLICTING_CONTROL'):
                    native.validate(args)

    def test_spawn_requires_own_registration(self):
        with patch.object(native,'_registered',-1):
            with self.assertRaisesRegex(RuntimeError,'NOT_LOADED'):
                native.plugin_ready()


class ASGICases(unittest.IsolatedAsyncioTestCase):
    async def test_start_stop(self):
        order=[]
        async def wrapped(scope,receive,send):
            order.append((await receive())['type'])
            await send(dict(type='lifespan.startup.complete'))
            order.append((await receive())['type'])
            await send(dict(type='lifespan.shutdown.complete'))
        async def send(message):order.append(message['type'])
        events=iter(['lifespan.startup','lifespan.shutdown'])
        async def receive():return dict(type=next(events))
        async def close():order.append('closed')
        async def initialize(app):
            order.append('attached')
            return NS(close=close)
        with patch.object(native,'initialize',initialize):
            await native.Middleware(wrapped)(dict(type='lifespan',app=object()),receive,send)
        self.assertEqual(order,['lifespan.startup','attached','lifespan.startup.complete',
                                'closed','lifespan.shutdown','lifespan.shutdown.complete'])

    async def test_stream_gate_and_cancel(self):
        from dcatpfi_tools.b3_control import Ingress
        gate=Ingress()
        controller=NS(gate=gate,current=True,completed=0)
        app=NS(state=NS(dcat_control=controller))
        ready=asyncio.Event()
        async def wrapped(scope,receive,send):
            ready.set()
            await asyncio.Event().wait()
        t=asyncio.create_task(native.Middleware(wrapped)(dict(type='http',path='/v1/completions',app=app),None,None))
        await asyncio.wait_for(ready.wait(),3)
        self.assertEqual(gate.inflight,1)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.assertEqual((gate.inflight,controller.completed),(0,0))


@unittest.skipUnless(hasattr(os,'geteuid') and hasattr(uds.socket,'AF_UNIX'), 'Linux target')
class SocketCases(unittest.IsolatedAsyncioTestCase):
    async def test_lifecycle(self):
        async def command(action,payload):
            return dict(exit_code=0,action=action,payload=payload)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'control.sock'
            with patch.dict(os.environ,{'DCAT_SERVICE_SOCKET':str(p)}):
                a=uds.LocalControl(NS(command=command))
                await a.start()
                try:
                    with self.assertRaises(OSError):
                        await uds.LocalControl(None).start()
                    self.assertEqual(p.stat().st_mode&0o777,0o600)
                    self.assertEqual((await asyncio.to_thread(uds.call,'status',{}))['action'],'status')
                    reply=await asyncio.to_thread(uds.call,'status','bad')
                    self.assertEqual(reply['exit_code'],4)
                    p.unlink()
                    p.write_text('new owner')
                finally:
                    await a.close()
                self.assertEqual(p.read_text(),'new owner')
                os.chmod(d,0o755)
                with self.assertRaisesRegex(ValueError,'PRIVATE_DIRECTORY'):
                    uds.address()


if __name__=='__main__':
    unittest.main()
