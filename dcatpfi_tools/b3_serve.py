"""Additive reviewed-runtime B.3 API; ordinary requests share the real vLLM scheduler."""
import asyncio
import contextvars
import copy
import hashlib
import importlib
import json
import os
import uuid
from .b3_control import Control,checked,OtherControllerPaused
from .b3_verified_control import VerifiedControl
from .b3_validation_requests import ValidationRequests


def install_engine():
    from demoncat.runtime.vllm_ascend.worker_extension.b3_engine import install
    install()


install_engine()  # Also executes in multiprocessing-spawn EngineCore imports.


def api_components(version=None, import_module=None):
    from .b3_host_entry import api_components as select
    return select(version, import_module)


def install(api_server, *, error_protocol='vllm.entrypoints.openai.engine.protocol', prefix_caching=False):
    from fastapi import APIRouter,Request
    from fastapi.responses import JSONResponse
    import httpx
    original=api_server.build_app
    def build_app(*args,**kwargs):
        app=original(*args,**kwargs);control=None;initializing=asyncio.Lock()
        validation_request=contextvars.ContextVar('b3_validation_request')
        async def get_control(request):
            nonlocal control
            async with initializing:
                if control is None:
                    engine=request.app.state.engine_client
                    async def rpc(action,payload):
                        from .b3_rpc import engine_rpc
                        return await engine_rpc(engine, action, payload)
                    identities=await rpc('group',{})
                    from fault_injection.b3.control_topology import review_identities
                    members=review_identities(identities)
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
                    async def internal(data,chat,c):
                        if not c.gate.closing or c.gate.inflight:
                            raise RuntimeError('M2_EXCLUSIVE_VALIDATION_GATE_REQUIRED')
                        if chat:
                            from .b3_visual_validation import prepare
                            await prepare(engine,c.gate,data)
                        return await invoke(data,validation_request.get(),chat,c,internal=True)
                    validation=ValidationRequests(os.environ.get('DCAT_B3_VALIDATION_CONFIG'),
                        os.environ.get('DCAT_B3_VALIDATION_SHA256'),internal)
                    controller=VerifiedControl
                    if os.environ.get('DCAT_V11_CONTRACT_AUTHORITY')=='dedicated-contract-candidate':
                        from .b3_contract_control import ContractControl
                        controller=ContractControl
                    from .b3_request_state_recovery import for_engine,prefix_for_engine
                    control=controller(rpc,pause,resume,members=members,state_recovery=for_engine(engine),
                        prefix_reset=prefix_for_engine(engine) if prefix_caching else None,
                        mode=os.environ.get('DCAT_B3_MODE','daily'),validation=validation)
            return control
        router=APIRouter()
        @router.post('/b3/control')
        async def command(request:Request):
            body=await request.json()
            c=await get_control(request)
            token=validation_request.set(request)
            try:return JSONResponse(await c.command(body['action'],body.get('payload',{})))
            finally:validation_request.reset(token)
        @router.get('/b3/readiness')
        async def readiness(request:Request):
            c=await get_control(request)
            return JSONResponse(dict(ready=not c.gate.quarantined,recovery_required=c.gate.quarantined,
                                     inflight=c.gate.inflight,mode=c.mode),status_code=503 if c.gate.quarantined else 200)
        async def invoke(data,raw_request,chat,c,internal=False):
            ErrorResponse=importlib.import_module(error_protocol).ErrorResponse
            rid=data.setdefault('request_id',uuid.uuid4().hex)
            key=hashlib.sha256(json.dumps({k:v for k,v in data.items() if k!='request_id'},sort_keys=True).encode()).hexdigest()
            if chat:
                from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
                result=await raw_request.app.state.openai_serving_chat.create_chat_completion(ChatCompletionRequest(**data),raw_request)
            else:
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                result=await raw_request.app.state.openai_serving_completion.create_completion(CompletionRequest(**data),raw_request)
            if isinstance(result,ErrorResponse):
                if internal:raise ValueError('B3_GENERATION_REJECTED:'+str(result.model_dump()))
                return JSONResponse(result.model_dump(),status_code=result.error.code),None
            body=result.model_dump()
            if not internal and c.active is None and not getattr(c, 'public_measurement', False):
                # A plain idle response is never evidence of a finite baseline.
                json.dumps(body, allow_nan=False)
                return body, []
            if not all(row['value'].get('model_step_observer',True) for row in c.catalogue):
                if internal:raise ValueError('M2_MODEL_STEP_OBSERVER_UNAVAILABLE')
                # An all-unknown environment exposes list/show and leaves
                # ordinary inference usable; it cannot inject any capability.
                json.dumps(body,allow_nan=False)
                return body,[]
            evidence=await c.rpc('evidence',dict(request_id='chatcmpl-'+rid if chat else 'cmpl-'+rid))
            status=await c.rpc('status',{})
            if c.mode=='daily':
                reasons=[row['value'].get('auto_clean_pending') for row in status if row.get('ok')]
                if any(reasons):
                    c.auto_clean_reason=next(reason for reason in reasons if reason)
                    if not internal:
                        json.dumps(body,allow_nan=False)
                        return body,evidence
            attribution=copy.deepcopy(evidence)
            if chat:
                for response in attribution:
                    response['value']['requests']={key.replace('chatcmpl-','cmpl-',1):value
                        for key,value in response['value']['requests'].items()}
            body=c.nonfinite(body,attribution,status,request_id=rid,baseline_key=key)
            return body,evidence
        async def generate(raw_request,chat):
            c=await get_control(raw_request)
            await c.bootstrap()
            if c.gate.quarantined:return JSONResponse(dict(error='B3_SERVICE_ISOLATED_RESTART_REQUIRED'),status_code=503)
            async with c.gate.request():
                data=await raw_request.json()
                if data.get('stream') or data.get('max_tokens') not in (1,4,8):
                    return JSONResponse(dict(error='B3_CANDIDATE_NONSTREAM_1_4_8_REQUIRED'),status_code=400)
                body,_=await invoke(data,raw_request,chat,c)
            if getattr(c,'auto_clean_reason',None) and c.active is not None:
                reason=c.auto_clean_reason
                token=validation_request.set(raw_request)
                try:recovery=await c.command('clean',{})
                finally:validation_request.reset(token)
                c.auto_clean_reason=None
                if recovery['exit_code']!=0:
                    return JSONResponse(dict(error='B3_AUTOMATIC_RECOVERY_FAILED',reason=reason,recovery=recovery),status_code=503)
                if isinstance(body,dict):body['dcatpfi_recovery']=dict(reason=reason,automatic_clean=True,health=recovery.get('health_check'))
            if isinstance(body,JSONResponse):return body
            return JSONResponse(body)
        @router.post('/v1/completions')
        async def completion(request:Request):return await generate(request,False)
        @router.post('/v1/chat/completions')
        async def chat_completion(request:Request):return await generate(request,True)
        app.router.routes[0:0]=router.routes
        return app
    api_server.build_app=build_app


def main():
    if os.environ.get('DCAT_V11_CONTRACT_AUTHORITY')=='dedicated-contract-candidate':
        # Fresh per launch; inherited by mp Workers, never returned or archived.
        # Callers cannot submit a PASS receipt to the shared registry.
        import secrets
        os.environ['DCAT_V11_HOST_ATTESTATION_KEY']=secrets.token_hex(32)
    import uvloop
    api_server,cli_setup,make_parser,parser_type,validate_args,error_protocol=api_components()
    cli_setup()
    parser=make_parser(parser_type(description='B3 dedicated candidate'))
    args=parser.parse_args()
    strict = os.environ.get('DCAT_V11_CONTRACT_AUTHORITY')=='dedicated-contract-candidate'
    extension='demoncat.runtime.vllm_ascend.worker_extension.'+('v11_contract_extension.V11ContractExtension' if strict else 'b3_extension.B3Extension')
    if getattr(args,'worker_extension_cls',None) not in (None,'',extension):
        raise ValueError('B3_STARTUP_EXTENSION_MODE_MISMATCH')
    args.worker_extension_cls=extension
    if args.host!='127.0.0.1':raise ValueError('B3_PRIVATE_HOST_REQUIRED')
    if args.enable_prefix_caching and os.environ.get('DCAT_B3_MODE','daily')!='daily':
        raise ValueError('C3_PREFIX_DAILY_CONTROL_REQUIRED')
    validate_args(args);install(api_server,error_protocol=error_protocol,prefix_caching=bool(args.enable_prefix_caching))
    uvloop.run(api_server.run_server(args))


if __name__=='__main__':main()
