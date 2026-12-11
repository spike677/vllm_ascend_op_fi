"""Real ASGI routing with a deterministic fake engine, no model or device.

Runs in the no-device product image (FastAPI present). Local environments
without serving dependencies explicitly report this test as skipped.
"""
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('fastapi'), 'Requires serving dependencies; run in no-device image')
class ServingRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_030_error_protocol_preserves_control_and_generation_routes(self):
        await self.run_routes('vllm.entrypoints.serve.engine.protocol')

    async def test_internal_verification_does_not_reenter_public_ingress_and_zero_hit_cleans(self):
        await self.run_routes('vllm.entrypoints.openai.engine.protocol')

    async def run_routes(self, error_protocol):
        import httpx
        from fastapi import FastAPI
        from test_verified_control import Backend
        from dcatpfi_tools import b3_serve

        class ErrorResponse:
            def __init__(self):self.error=types.SimpleNamespace(code=400)
            def model_dump(self):return dict(error={'code':400,'message':'request rejected'})

        class RequestModel:
            def __init__(self, **fields):self.__dict__.update(fields)

        class Result:
            def __init__(self,text):self.text=text
            def model_dump(self):return dict(choices=[dict(index=0,text=self.text,finish_reason='length')])

        class Engine(Backend):
            def __init__(self):
                super().__init__(); self.rid=None; self.reject_request=False; self.request_sequence=0

            async def collective_rpc(self, method, args):
                action,payload=args
                if action=='group':
                    return [dict(rank=r,ok=True,value={'members':list(self.members),'data_members':list(self.members),'local_rank':i}) for i,r in enumerate(self.members)]
                if action=='evidence':
                    active=self.owner is not None and not self.zero
                    step=dict(logits_sha256=('b' if active else 'a')*64,request_row_join=True,nan=0,posinf=0,neginf=0)
                    return [dict(rank=r,ok=True,value=dict(requests={self.rid:[step]})) for r in self.members]
                rows=await super().rpc(action,payload)
                if action=='bootstrap':
                    for row in rows:
                        row['value']['model_step_observer']=True
                        for entry in row['value']['recipes'].values():
                            entry['environment']=dict(state='available_unvalidated')
                if action in ('status','enable'):
                    for row in rows:row['value']['requests']=[self.rid] if self.fault_ran else []
                if action=='frames':
                    for row in rows:row['value']['frames'][0]['scheduled']={self.rid:8}
                return rows

            async def create_completion(self, request, raw_request):
                if self.reject_request:return ErrorResponse()
                await asyncio.sleep(.001)
                self.request_sequence+=1
                self.rid='cmpl-'+request.request_id+'-0-'+format(self.request_sequence,'08x')
                self.fault_ran=self.owner is not None
                return Result('fault' if self.fault_ran and not self.zero else 'baseline')

        engine=Engine()
        def build_app():
            app=FastAPI();app.state.engine_client=engine;app.state.openai_serving_completion=engine
            @app.get('/is_paused')
            async def paused():return dict(is_paused=engine.paused)
            @app.post('/pause')
            async def pause():
                engine.paused=True;return dict(status='paused')
            @app.post('/resume')
            async def resume():
                engine.paused=False;engine.resumes+=1;return dict(status='resumed')
            return app
        api=types.SimpleNamespace(build_app=build_app)
        b3_serve.install(api,error_protocol=error_protocol);app=api.build_app()
        modules={}
        for name,fields in {
            error_protocol:dict(ErrorResponse=ErrorResponse),
            'vllm.entrypoints.openai.completion.protocol':dict(CompletionRequest=RequestModel)}.items():
            module=types.ModuleType(name);module.__dict__.update(fields);modules[name]=module
        original_client=httpx.AsyncClient
        def local_client(*args,**kwargs):
            kwargs['transport']=httpx.ASGITransport(app=app)
            return original_client(*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            manifest=Path(directory)/'manifest.json'
            request=dict(model='fake',prompt='test',seed=42,temperature=0,max_tokens=4)
            raw=json.dumps(dict(schema='dcat.inject-validation.v1',profiles={'text':dict(endpoint='completion',
                request=request,timeout_seconds=2)},recipes={'n0':'text'})).encode();manifest.write_bytes(raw)
            env=dict(DCAT_B3_PORT='19999',DCAT_B3_MODE='daily',DCAT_B3_VALIDATION_CONFIG=str(manifest),
                     DCAT_B3_VALIDATION_SHA256=hashlib.sha256(raw).hexdigest())
            with patch.dict(os.environ,env),patch.dict(sys.modules,modules),patch.object(httpx,'AsyncClient',local_client):
                async with original_client(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                    async def command(action,payload=None):
                        return (await asyncio.wait_for(client.post('/b3/control',json=dict(action=action,payload=payload or {})),3)).json()
                    result=await command('enable',dict(name='n0',owner='first'))
                    self.assertEqual(result['exit_code'],0,result)
                    self.assertEqual(result['verification']['status'],'HIT_AND_CONSUMER_PROVEN')
                    response=await client.post('/v1/completions',json=request)
                    self.assertEqual(response.status_code,200)
                    self.assertEqual(response.json()['choices'][0]['text'],'fault')
                    self.assertEqual((await command('clean'))['exit_code'],0)
                    engine.zero=True
                    result=await command('enable',dict(name='n0',owner='second'))
                    self.assertEqual(result['exit_code'],4,result)
                    self.assertTrue(result['automatic_clean']);self.assertTrue(result['recovery_proven'])
                    self.assertIsNone(engine.owner)
                    self.assertEqual((await client.get('/b3/readiness')).status_code,200)
                    engine.reject_request=True
                    response=await client.post('/v1/completions',json=request)
                    self.assertEqual(response.status_code,400)


if __name__=='__main__':unittest.main()
