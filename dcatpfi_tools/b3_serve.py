"""Additive 0.26 B.3 API; ordinary requests share the real vLLM scheduler."""
import asyncio
import hashlib
import json
import os
import uuid
from .b3_control import Control,checked,OtherControllerPaused


def install_engine():
    from demoncat.runtime.vllm_ascend.worker_extension.b3_engine import install
    install()


install_engine()  # Also executes in multiprocessing-spawn EngineCore imports.


def install(api_server):
    from fastapi import APIRouter,Request
    from fastapi.responses import JSONResponse
    import httpx
    original=api_server.build_app
    def build_app(*args,**kwargs):
        app=original(*args,**kwargs);control=None;initializing=asyncio.Lock()
        async def get_control(request):
            nonlocal control
            async with initializing:
                if control is None:
                    engine=request.app.state.engine_client
                    async def rpc(action,payload):
                        return await engine.collective_rpc('demoncat_b3',args=(action,payload))
                    identities=await rpc('group',{})
                    members=tuple(identities[0]['value']['members'])
                    if not checked(identities,members) or any(tuple(r['value']['members'])!=members for r in identities):
                        raise ValueError('B3_API_GROUP_IDENTITY_UNPROVEN')
                    async def endpoint(path,method='GET'):
                        async with httpx.AsyncClient(timeout=180) as client:
                            response=await client.request(method,'http://127.0.0.1:'+os.environ['DCAT_B3_PORT']+path,
                                                          json={} if method=='POST' else None)
                            response.raise_for_status();return response.json()
                    async def pause():
                        if (await endpoint('/is_paused'))['is_paused']:raise OtherControllerPaused('B3_OTHER_CONTROLLER_PAUSED')
                        reply=await endpoint('/pause?mode=wait&clear_cache=false','POST')
                        if reply.get('status')!='paused' or not (await endpoint('/is_paused'))['is_paused']:
                            raise RuntimeError('B3_PAUSE_UNPROVEN')
                    async def resume():
                        reply=await endpoint('/resume','POST')
                        if reply.get('status')!='resumed' or (await endpoint('/is_paused'))['is_paused']:
                            raise RuntimeError('B3_RESUME_UNPROVEN')
                    control=Control(rpc,pause,resume,members=members,mode=os.environ.get('DCAT_B3_MODE','daily'))
            return control
        router=APIRouter()
        @router.post('/b3/control')
        async def command(request:Request):
            body=await request.json()
            c=await get_control(request)
            return JSONResponse(await c.command(body['action'],body.get('payload',{})))
        @router.get('/b3/readiness')
        async def readiness(request:Request):
            c=await get_control(request)
            return JSONResponse(dict(ready=not c.gate.quarantined,recovery_required=c.gate.quarantined,
                                     inflight=c.gate.inflight,mode=c.mode),status_code=503 if c.gate.quarantined else 200)
        async def generate(raw_request,chat):
            from vllm.entrypoints.openai.engine.protocol import ErrorResponse
            c=await get_control(raw_request)
            await c.bootstrap()
            if c.gate.quarantined:return JSONResponse(dict(error='B3_SERVICE_ISOLATED_RESTART_REQUIRED'),status_code=503)
            async with c.gate.request():
                data=await raw_request.json()
                if data.get('stream') or data.get('max_tokens') not in (1,4,8):
                    return JSONResponse(dict(error='B3_CANDIDATE_NONSTREAM_1_4_8_REQUIRED'),status_code=400)
                rid=data.setdefault('request_id',uuid.uuid4().hex)
                key=hashlib.sha256(json.dumps({k:v for k,v in data.items() if k!='request_id'},sort_keys=True).encode()).hexdigest()
                if chat:
                    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
                    result=await raw_request.app.state.openai_serving_chat.create_chat_completion(ChatCompletionRequest(**data),raw_request)
                else:
                    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                    result=await raw_request.app.state.openai_serving_completion.create_completion(CompletionRequest(**data),raw_request)
                if isinstance(result,ErrorResponse):return JSONResponse(result.model_dump(),status_code=result.error.code)
                body=result.model_dump()
                # This observation does not serialize business requests. Each
                # Worker record is joined to this request's actual sampled row.
                evidence=await c.rpc('evidence',dict(request_id='cmpl-'+rid if not chat else 'chatcmpl-'+rid))
                status=await c.rpc('status',{})
                if chat:
                    for response in evidence:
                        response['value']['requests']={key.replace('chatcmpl-','cmpl-',1):value
                            for key,value in response['value']['requests'].items()}
                body=c.nonfinite(body,evidence,status,request_id=rid,baseline_key=key)
                return JSONResponse(body)
        @router.post('/v1/completions')
        async def completion(request:Request):return await generate(request,False)
        @router.post('/v1/chat/completions')
        async def chat_completion(request:Request):return await generate(request,True)
        app.router.routes[0:0]=router.routes
        return app
    api_server.build_app=build_app


def main():
    import uvloop
    from vllm.entrypoints.openai import api_server
    api_server.cli_env_setup()
    parser=api_server.make_arg_parser(api_server.FlexibleArgumentParser(description='B3 dedicated candidate'))
    args=parser.parse_args()
    if args.host!='127.0.0.1' or args.enable_prefix_caching:raise ValueError('B3_PRIVATE_PREFIX_DISABLED_REQUIRED')
    api_server.validate_parsed_serve_args(args);install(api_server)
    uvloop.run(api_server.run_server(args))


if __name__=='__main__':main()
