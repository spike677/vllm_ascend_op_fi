"""Pinned 0.26 private pilot server; delegates real completion generation."""
import hashlib
import json
import os
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
import httpx

from .control import PilotControl, install_engine_kv_barrier

# multiprocessing spawn imports this module in EngineCore as well. The opt-in
# guard leaves the first-window image and its source files untouched.
install_engine_kv_barrier()


def install(api_server):
    original = api_server.build_app

    def build_app(*args, **kwargs):
        app = original(*args, **kwargs)
        control = None

        def get_control(request):
            nonlocal control
            if control is None:
                engine = request.app.state.engine_client
                async def rpc(action, payload):
                    return await engine.collective_rpc('demoncat_b3', args=(action, payload))
                async def endpoint(path, method='GET'):
                    port = int(os.environ['DCAT_B3_PORT'])
                    async with httpx.AsyncClient(timeout=180) as client:
                        reply = await client.request(method, f'http://127.0.0.1:{port}' + path, json={} if method == 'POST' else None)
                        reply.raise_for_status()
                        return reply.json()
                async def pause():
                    if (await endpoint('/is_paused'))['is_paused']:
                        raise ValueError('B3_OTHER_CONTROLLER_PAUSED')
                    result = await endpoint('/pause?mode=wait&clear_cache=false', 'POST')
                    if result.get('status') != 'paused' or not (await endpoint('/is_paused'))['is_paused']:
                        raise RuntimeError('B3_PAUSE_UNPROVEN')
                async def resume():
                    result = await endpoint('/resume', 'POST')
                    if result.get('status') != 'resumed' or (await endpoint('/is_paused'))['is_paused']:
                        raise RuntimeError('B3_RESUME_UNPROVEN')
                control = PilotControl(rpc, pause, resume)
            return control

        router = APIRouter()

        @router.post('/b3/control')
        async def command(request: Request):
            body = await request.json()
            reply = await get_control(request).command(body['action'], body.get('payload', {}))
            return JSONResponse(reply)

        @router.get('/b3/readiness')
        async def readiness(request: Request):
            c = get_control(request)
            return JSONResponse(dict(ready=not c.quarantined, recovery_required=c.quarantined),
                                status_code=503 if c.quarantined else 200)

        @router.post('/v1/completions')
        async def completion(raw_request: Request):
            from vllm.entrypoints.openai.completion.protocol import CompletionRequest
            from vllm.entrypoints.openai.engine.protocol import ErrorResponse
            c = get_control(raw_request)
            async with c.lock:
                await c.bootstrap()
                if c.quarantined:
                    return JSONResponse(dict(error='B3_RECOVERY_REQUIRED_RESTART'), status_code=503)
                data = await raw_request.json()
                if data.get('stream') or data.get('temperature', 0) != 0 or data.get('max_tokens') not in (1, 4, 8):
                    return JSONResponse(dict(error='B3_PILOT_GREEDY_NONSTREAM_1_4_8_REQUIRED'), status_code=400)
                rid = data.setdefault('request_id', uuid.uuid4().hex)
                key_data = {k: v for k, v in data.items() if k not in ('request_id',)}
                key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
                request = CompletionRequest(**data)
                result = await raw_request.app.state.openai_serving_completion.create_completion(request, raw_request)
                if isinstance(result, ErrorResponse):
                    return JSONResponse(result.model_dump(), status_code=result.error.code)
                body = result.model_dump()
                # Nonfinite-capable recipes require a real per-request logits
                # witness even with the optional full-logit measurement off.
                if c.active is None or c.active[0]['row'] in (18, 23):
                    evidence = await c.rpc('evidence', dict(request_id='cmpl-' + rid))
                    status = await c.rpc('status', {})
                    body = c.nonfinite(body, evidence, status, request_id=rid, baseline_key=key)
                return JSONResponse(body)

        # These routes precede stock completion serialization; no nonfinite
        # value reaches JSONResponse and no sampled token is substituted.
        app.router.routes[0:0] = router.routes
        return app
    api_server.build_app = build_app


def main():
    import uvloop
    from vllm.entrypoints.openai import api_server
    api_server.cli_env_setup()
    parser = api_server.make_arg_parser(api_server.FlexibleArgumentParser(description='B3 development pilot'))
    args = parser.parse_args()
    if args.host != '127.0.0.1' or args.tensor_parallel_size != 2 or args.enable_prefix_caching:
        raise ValueError('B3_PRIVATE_TP2_PREFIX_DISABLED_REQUIRED')
    api_server.validate_parsed_serve_args(args)
    install(api_server)
    uvloop.run(api_server.run_server(args))


if __name__ == '__main__':
    main()
