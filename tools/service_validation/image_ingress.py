"""No-device native registration test. Never serve, authorize, or access field code."""
import asyncio
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace
from unittest.mock import patch


def require(v,msg):
    if not v:
        raise ValueError('IMAGE_INGRESS_'+msg)


async def check():
    here=Path(__file__).resolve().parent
    require(not list(Path('/dev').glob('davinci*')) and not (here/'dcatpfi_tools').exists()
            and not (here/'fault_injection').exists() and not os.environ.get('PYTHONPATH'),'ISOLATION')
    sys.path.append(str(here))
    import static_image
    static_image.prepare(os.environ,[e for d in metadata.distributions() for e in d.entry_points])
    os.environ.update(DCAT_DEDICATED_DP='isolated-q4-2x2',DCAT_SERVICE_PROFILE='q4',
            DCAT_DEDICATED_TASK='visual',DCAT_DISCOVERY_RUN_ID='1'*32,DCAT_TESTER_KEY=os.urandom(20).hex())
    from fastapi import FastAPI
    from starlette.responses import StreamingResponse
    import torch
    from vllm.entrypoints.cli.serve import ServeSubcommand,FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.serve.middleware import register
    from tools.service_validation.paired_q4 import arguments,configuration
    from dcatpfi_tools import service_dedicated as control,service_dedicated_gate as gate
    from dcatpfi_tools.service_install import installed_files

    cli=ServeSubcommand()
    parser=FlexibleArgumentParser()
    cli.subparser_init(parser.add_subparsers())
    argv=arguments('/model',19789)
    opts=parser.parse_args(argv)
    cli.validate(opts)
    opts.model=opts.model_tag
    cfg=AsyncEngineArgs.from_cli_args(opts)
    declared=configuration(opts,cfg)
    stack=control.validate(opts)
    require(not torch.distributed.is_initialized(),'NO_RPC')
    static_image.verify_idle()
    calls=[]
    event=asyncio.Event()
    release=asyncio.Event()

    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'lease').touch()
        gate.save(root/'open',{'run':os.environ['DCAT_DISCOVERY_RUN_ID']})
        g=gate.PairGate(root,SimpleNamespace(front={'api_index':0}))
        app=FastAPI()
        app.state.args=opts

        async def chunks():
            yield b'part'
            event.set()
            await release.wait()
            yield b'end'

        @app.post('/v1/chat/completions')
        async def example():
            return StreamingResponse(chunks())

        @app.get('/health')
        async def health():
            return {'ok':True}

        async def start(application,*,entry):
            # This probe stops before worker or engine discovery. Exercise
            # the actual validation of the built ASGI chain in lifespan.
            require(app is application and entry.gate is None,'LIFESPAN')
            g.check_ingress=gate.bind_ingress(application,entry,control.paired_layout())
            return g

        async def companion(self,scope,receive,send):
            if scope['type']=='http':
                calls.append([scope['path'],g.inflight])
            await self.app(scope,receive,send)

        def init(self,app):
            self.app=app

        synthetic=ModuleType('anomaly_middleware')
        synthetic.AnomalyMiddleware=type('AnomalyMiddleware',(),dict(__init__=init,
            __call__=companion,__module__=synthetic.__name__))
        require(synthetic.__name__ not in sys.modules,'UNEXPECTED_SITE_MODULE')
        scope=dict(type='http',asgi={'version':'3.0','spec_version':'2.4'},http_version='1.1',
                   server=('127.0.0.1',19789),client=('127.0.0.1',1234),scheme='http',
                   path='/v1/chat/completions',root_path='',query_string=b'',method='POST',
                   headers=[(b'x-dcat-test',os.environ['DCAT_TESTER_KEY'].encode())])

        async def request(**changes):
            messages=[]
            async def send(ev):
                messages.append(ev)
            async def receive():
                return await asyncio.Future()
            await app(dict(scope,**changes),receive,send)
            return messages[0]['status'],b''.join(m.get('body',b'') for m in messages[1:])

        # Only this process contains the synthetic class. No site module
        # or engine is installed or executed by this no-device test.
        with patch.dict(sys.modules,anomaly_middleware=synthetic),patch.object(control,'start',start):
            register.init_entrypoints_middleware(opts,app,('generate',))
            incoming=asyncio.Queue()
            outgoing=asyncio.Queue()
            lifetime=asyncio.create_task(app(dict(type='lifespan',state={}),incoming.get,outgoing.put))
            await incoming.put(dict(type='lifespan.startup'))
            first=await asyncio.wait_for(outgoing.get(),10)
            require(first['type']=='lifespan.startup.complete' and callable(g.check_ingress),
                    'CHAIN_'+str(first.get('message',''))[-255:])
            require((await request(headers=[]))[0]==403 and not calls,'UNAUTHORIZED')
            task=asyncio.create_task(request())
            await asyncio.wait_for(event.wait(),10)
            with gate.lease(root,True) as locked:
                require(not locked and g.inflight==1 and not g.completed,'STREAM_LEASE')
            (root/'hold').touch()
            require((await request())[0]==503 and
                    (await request(method='GET',headers=[],path='/health'))[0]==200,'HOLD')
            release.set()
            require(await task==(200,b'partend') and g.accepted==g.completed==1 and not g.inflight
                    and calls==[[scope['path'],1],['/health',1]],'COMPLETE')
            await incoming.put(dict(type='lifespan.shutdown'))
            require((await asyncio.wait_for(outgoing.get(),10))['type']=='lifespan.shutdown.complete','CLOSE')
            await asyncio.wait_for(lifetime,10)

    static_image.verify_idle()
    require(not torch.distributed.is_initialized(),'NO_GROUP')
    return dict(declared=declared,argv=argv,
                installed=installed_files()['sha256'],scheduler_sources=stack,
                register=sha256(Path(register.__file__).read_bytes()).hexdigest(),
                actual_stack=[x.cls.__module__+'.'+x.cls.__qualname__ for x in app.user_middleware],
                companion_calls=calls,stream_lease=True,unauthorized=403,hold=503,
                inflight=g.inflight,accepted=g.accepted,completed=g.completed,
                synthetic_companion=True,synthetic_engine_boundary=True,devices_used=False,
                service_started=False,field_handler_tested=False,qualification_granted=False)


if __name__=='__main__':
    print('CHECKED_INGRESS '+json.dumps(asyncio.run(check()),sort_keys=True,allow_nan=False))
