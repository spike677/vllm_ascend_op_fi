"""Dedicated loopback, readonly contract survey for actual N-rank deployments."""
import asyncio
import json
import os
import uuid

EXTENSION = 'demoncat.runtime.vllm_ascend.worker_extension.v11_survey_extension.V11SurveyExtension'


class ReadonlyGate:
    """Wrap the already-built ASGI stack; vLLM may build it before returning app."""
    def __init__(self, app, lock):
        self.app, self.lock = app, lock

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not scope['path'].startswith(('/v1/', '/v11/')):
            return await self.app(scope, receive, send)
        from fastapi.responses import JSONResponse
        saved = []
        if scope['path'].startswith('/v1/') and scope['method'] == 'POST':
            size = 0
            while True:
                message = await receive()
                if message['type'] != 'http.request':
                    return
                saved.append(message); size += len(message.get('body', b''))
                if size > 8 * 1024 * 1024:
                    return await JSONResponse({'error': 'READONLY_REQUEST_TOO_LARGE'}, status_code=413)(scope, receive, send)
                if not message.get('more_body', False):
                    break
            try:
                body = json.loads(b''.join(m.get('body', b'') for m in saved))
            except (ValueError, UnicodeError):
                body = None  # the original route supplies its normal parse error
            if isinstance(body, dict) and body.get('stream'):
                return await JSONResponse({'error': 'READONLY_SURVEY_NONSTREAMING_REQUIRED'}, status_code=400)(scope, receive, send)
        async def replay():
            return saved.pop(0) if saved else await receive()
        # Keep the lock until the complete ASGI response has been sent, not
        # merely until a StreamingResponse object has been constructed.
        async with self.lock:
            return await self.app(scope, replay, send)


def validate(args, members):
    if args.host != '127.0.0.1' or args.worker_extension_cls != EXTENSION:
        raise ValueError('CONTRACT_SURVEY_DEDICATED_LOOPBACK_REQUIRED')
    if (not isinstance(members, list) or not members or len(set(members)) != len(members)
        or any(type(r) is not int or r < 0 for r in members)
        or len(members) != args.tensor_parallel_size):
        raise ValueError('CONTRACT_SURVEY_EXPLICIT_TP_MEMBERS_REQUIRED')
    if os.environ.get('DCAT_B3_PILOT_AUTHORITY') or os.environ.get('DCAT_B3_KV_ENGINE') == '1':
        raise ValueError('CONTRACT_SURVEY_MUST_NOT_INSTALL_INJECTION_RUNTIME')
    if os.environ.get('DCAT_CONTRACT_SURVEY_AUTHORITY') != 'dedicated-readonly-only':
        raise ValueError('CONTRACT_SURVEY_AUTHORITY_REQUIRED')
    return dict(members=members, read_only=True, injection_allowed=False)


def install(api, members):
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    original = api.build_app
    def build_app(*args, **kwargs):
        app = original(*args, **kwargs)
        router, lock = APIRouter(), asyncio.Lock()

        @router.get('/v11/contracts')
        async def survey(request: Request):
            from fault_injection.b3.deployment_bindings import combine_reports
            control_round = uuid.uuid4().hex
            rows = await request.app.state.engine_client.collective_rpc('dcat_v11_contract_survey', args=(control_round,))
            report = combine_reports(rows, members, control_round=control_round)
            return JSONResponse(report, status_code=200 if report['status'] == 'READONLY_COMPLETE' else 409)

        @router.post('/v11/contracts/capture/{action}')
        async def capture(action: str, request: Request):
            if action not in ('start', 'stop', 'page'):
                return JSONResponse({'error': 'READONLY_CAPTURE_ACTION_INVALID'}, status_code=400)
            payload = await request.json()
            rows = await request.app.state.engine_client.collective_rpc('dcat_v11_contract_capture', args=(action, payload))
            if (len(rows) != len(members) or sorted(r['rank'] for r in rows) != sorted(members)):
                return JSONResponse({'error': 'READONLY_CAPTURE_RANK_SET_UNPROVEN'}, status_code=409)
            return JSONResponse({'action': action, 'ranks': rows, 'injection_allowed': False})

        app.include_router(router)
        app.middleware_stack = ReadonlyGate(app.middleware_stack or app.build_middleware_stack(), lock)
        return app
    api.build_app = build_app


def api_components(import_module=None):
    """Bind the module that actually calls build_app, including the 0.30 move."""
    if import_module is None:
        from importlib import import_module
    old = import_module('vllm.entrypoints.openai.api_server')
    fields = ('cli_env_setup', 'make_arg_parser', 'FlexibleArgumentParser', 'validate_parsed_serve_args')
    if all(callable(getattr(old, name, None)) for name in fields):
        return (old,) + tuple(getattr(old, name) for name in fields)
    # 0.30's openai.api_server is a compatibility re-export. Patching its
    # build_app would not patch run_server's actual module-global reference.
    entry = import_module('vllm.entrypoints.launchers.api_server.entry')
    cli = import_module('vllm.entrypoints.launchers.cli_args')
    utils = import_module('vllm.entrypoints.serve.utils.api_utils')
    parser = import_module('vllm.utils.argparse_utils')
    return entry, utils.cli_env_setup, cli.make_arg_parser, parser.FlexibleArgumentParser, cli.validate_parsed_serve_args


def main():
    import uvloop
    api_server, cli_setup, make_parser, parser_type, validate_args = api_components()
    cli_setup()
    parser = make_parser(parser_type(description='Readonly shared-contract survey'))
    args = parser.parse_args()
    members = json.loads(os.environ.get('DCAT_CONTRACT_SURVEY_MEMBERS', 'null'))
    validate(args, members)
    validate_args(args)
    install(api_server, members)
    uvloop.run(api_server.run_server(args))


if __name__ == '__main__':
    main()
