"""Private Qwen4 ingress. Real ASGI calls, synthetic site companion and no engines."""
import asyncio
import contextlib
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_dedicated as control
from dcatpfi_tools import service_dedicated_gate as gate


def args():
    return NS(port=19789,tensor_parallel_size=2,data_parallel_size=2,
              data_parallel_size_local=2,pipeline_parallel_size=1,
              api_server_count=1,load_format='auto',host='127.0.0.1',
              enable_expert_parallel=True,enforce_eager=True,
              worker_extension_cls='dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
              middleware=[gate.ANOMALY,gate.ENTRY])


class Companion:
    """No code or settings from the field service are imported in this test."""
    def __init__(self,app):
        self.app=app
        self.calls=[]

    async def __call__(self,scope,receive,send):
        self.calls.append(scope['type'])
        await self.app(scope,receive,send)


def stack(root):
    mod=ModuleType('anomaly_middleware')
    mod.AnomalyMiddleware=type('AnomalyMiddleware',(Companion,),dict(__module__=mod.__name__))
    business=mod.AnomalyMiddleware(root)
    entry=gate.Middleware(business)
    return mod,entry,business


class ErrorLayer:
    def __init__(self,app):
        self.app=app


class Response:
    def __init__(self,status_code):
        self.status=status_code
    async def __call__(self,scope,receive,send):
        await send(dict(type='http.response.start',status=self.status,headers=[]))
        await send(dict(type='http.response.body',body=b''))


class Ingress(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x2',
            DCAT_SERVICE_PROFILE='q4',DCAT_DEDICATED_TASK='visual',
            DCAT_TP_PROFILE='',DCAT_QUANT_SAMPLE='',DCAT_TESTER_KEY='local',
            DCAT_DISCOVERY_RUN_ID='0'*32))
        self.events=[]
        self.action='ok'
        self.block=asyncio.Event()
        self.release=asyncio.Event()
        self.options=args()
        self.mod,self.entry,self.business=stack(self.application)
        self.enterContext(patch.dict(sys.modules,anomaly_middleware=self.mod))
        try:
            from starlette.middleware.errors import ServerErrorMiddleware
        except ImportError:
            self.enterContext(patch.dict(sys.modules,{
                'starlette.middleware.errors':NS(ServerErrorMiddleware=ErrorLayer),
                'starlette.responses':NS(Response=Response)}))
            ServerErrorMiddleware=ErrorLayer
        self.app=NS(state=NS(args=self.options),middleware_stack=ServerErrorMiddleware(self.entry),
                    user_middleware=[NS(cls=gate.Middleware),NS(cls=type(self.business)),NS(cls=object)])
        g=self.gate=gate.PairGate(self.root,NS(front={'api_index':0}))
        (self.root/'lease').touch()
        gate.save(self.root/'open',dict(run=g.epoch,generation=0))
        if os.name=='nt':
            self.enterContext(patch.object(gate,'lease',lambda *a:contextlib.nullcontext(True)))
        self.entry.gate=g
        g.check_ingress=gate.bind_ingress(self.app,self.entry,control.paired_layout())

    async def application(self,scope,receive,send):
        if scope['type']=='lifespan':
            await send(dict(type='lifespan.startup.complete'))
            await send(dict(type='lifespan.shutdown.complete'))
            return
        self.assertEqual(self.gate.inflight,int(scope['method']=='POST'))
        if self.action=='exception':
            raise RuntimeError('site exception')
        await send(dict(type='http.response.start',status=418 if self.action=='error' else 200))
        if self.action in ('stream','disconnect'):
            await send(dict(type='http.response.body',more_body=True,body=b'part'))
            self.block.set()
            await self.release.wait()
        if self.action=='disconnect':
            return
        await send(dict(type='http.response.body',body=b'last'))

    async def request(self,key=b'local',path='/v1/chat/completions',method='POST',kind='http'):
        async def sent(event):
            self.events.append(event)
        await self.entry(dict(type=kind,method=method,path=path,app=self.app,
                              headers=[(b'x-dcat-test',key)]),None,sent)

    @patch.object(control,'verified_stack',lambda:{'checked':True})
    def test_declaration(self):
        a=self.options
        self.assertTrue(control.validate(a)['checked'])
        for invalid in ([gate.ENTRY,gate.ANOMALY],[gate.ANOMALY],[gate.ENTRY]*2,
                        [gate.ANOMALY]*2+[gate.ENTRY],['unknown.Entry',gate.ENTRY]):
            a.middleware=invalid
            with self.assertRaisesRegex(ValueError,'PRIVATE_LOCAL_PAIR'):
                control.validate(a)
        a.middleware=[gate.ANOMALY,gate.ENTRY]
        for layout in (None,('v41',8),('q4',1)):
            with self.assertRaisesRegex(ValueError,'PRIVATE_LOCAL_PAIR'):
                gate.declared_middlewares(a,layout)
        a.api_server_count=2
        with self.assertRaisesRegex(ValueError,'DECLARED_PAIR'):
            control.validate(a)
        a.api_server_count=1
        a.data_parallel_external_lb=True
        with self.assertRaisesRegex(ValueError,'PRIVATE_LOCAL_PAIR'):
            control.validate(a)

    async def test_entry_precedes_business(self):
        await self.request()
        self.assertEqual((self.gate.accepted,self.gate.completed,self.gate.inflight),(1,1,0))
        await self.request(key=b'missing')
        self.assertEqual(self.events[-2]['status'],403)
        (self.root/'hold').touch()
        await self.request()
        self.assertEqual(self.events[-2]['status'],503)
        self.assertEqual(self.business.calls,['http'])
        for path in ('/health','/metrics','/v1/models'):
            await self.request(path=path,method='GET')
        self.assertEqual(len(self.business.calls),4)
        self.assertEqual(self.gate.accepted,1)

    async def test_hold_while_stream_inflight(self):
        self.action='stream'
        task=asyncio.create_task(self.request())
        await asyncio.wait_for(self.block.wait(),3)
        self.assertEqual((self.gate.accepted,self.gate.inflight,self.gate.completed),(1,1,0))
        if os.name=='posix':
            with gate.lease(self.root,True) as ok:
                self.assertFalse(ok)
        (self.root/'hold').touch()
        await self.request()
        self.assertEqual(self.events[-2]['status'],503)
        self.release.set()
        await task
        self.assertEqual((self.gate.accepted,self.gate.inflight,self.gate.completed),(1,0,1))

    async def test_disconnect(self):
        self.action='disconnect'
        self.release.set()
        with self.assertRaisesRegex(ValueError,'DELIVERY'):
            await self.request()
        self.assertEqual((self.gate.inflight,self.gate.completed),(0,0))
        self.assertTrue(self.gate.quarantined)

    async def test_client_cancel(self):
        self.action='stream'
        task=asyncio.create_task(self.request())
        await asyncio.wait_for(self.block.wait(),3)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual((self.gate.inflight,self.gate.completed),(0,0))
        self.assertTrue(self.gate.quarantined)

    async def test_handler_response_and_isolation(self):
        self.action='error'
        with self.assertRaisesRegex(ValueError,'DELIVERY'):
            await self.request()
        self.assertEqual(self.events[0]['status'],418)
        self.assertTrue(self.gate.failed)
        self.assertEqual((self.gate.inflight,self.gate.completed),(0,0))
        await self.request()
        self.assertEqual(self.events[-2]['status'],503)
        self.assertEqual(len(self.business.calls),1)

    async def test_business_exception(self):
        self.action='exception'
        with self.assertRaisesRegex(RuntimeError,'site exception'):
            await self.request()
        self.assertTrue(self.gate.quarantined)
        self.assertEqual((self.gate.inflight,self.gate.completed),(0,0))

    async def test_chain_is_pinned(self):
        for change in ('reverse','duplicate','out_of_chain','replaced'):
            with self.subTest(change=change):
                order=list(self.app.user_middleware)
                if change=='reverse':
                    order.reverse()
                if change=='duplicate':
                    order.append(order[0])
                if change=='out_of_chain':
                    obj,key,target=self.app.middleware_stack,'app',self.business
                elif change=='replaced':
                    obj,key,target=self.entry,'app',type(self.business)(self.application)
                else:
                    obj,key,target=self.app,'user_middleware',order
                with patch.object(obj,key,target),self.assertRaisesRegex(ValueError,'INGRESS_ORDER'):
                    self.gate.check_ingress()
        self.app.user_middleware.reverse()
        with self.assertRaisesRegex(ValueError,'INGRESS_ORDER'):
            await self.request()
        self.assertTrue(self.gate.failed)
        self.assertFalse(self.business.calls)

    async def test_lifespan(self):
        self.entry.gate=None
        with patch.object(control,'start',return_value=self.gate) as start,patch.object(self.gate,'close') as close:
            await self.request(kind='lifespan')
            start.assert_awaited_once_with(self.app,entry=self.entry)
            close.assert_awaited_once()
        self.assertIsNone(self.entry.gate)
        with self.assertRaisesRegex(ValueError,'API_RESTART'):
            await self.request(kind='lifespan')
        self.assertEqual([x['type'] for x in self.events],['lifespan.startup.complete','lifespan.shutdown.complete'])

    async def test_startup_error(self):
        self.entry.gate=None
        with patch.object(control,'start',side_effect=ValueError('INGRESS_ORDER')):
            with self.assertRaisesRegex(ValueError,'INGRESS_ORDER'):
                await self.request(kind='lifespan')
        self.assertEqual([x['type'] for x in self.events],['lifespan.startup.failed'])
        self.assertIsNone(self.entry.gate)
