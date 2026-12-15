"""Dedicated eager service. Keep the upstream OpenAI routes and request protocol."""
import os
from .service_engine import install

# EngineCore is launched with multiprocessing spawn.
if __name__ in ('__main__', '__mp_main__'):
    install()


class Admission:
    """Keep admission until the final ASGI response, including streams and cancellations."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from starlette.responses import JSONResponse
        if scope['type'] != 'http' or scope['path'] == '/b3/control':
            return await self.app(scope, receive, send)
        controller = scope['app'].state.dcat_control
        try:
            async with controller.gate.request():
                await self.app(scope, receive, send)
                if scope['path'] in ('/v1/completions', '/v1/chat/completions') and controller.current:
                    controller.completed += 1
        except RuntimeError as exc:
            if str(exc) != 'B3_SERVICE_ISOLATED_RESTART_REQUIRED':
                raise
            return await JSONResponse(controller.failure, 503)(scope, receive, send)


def attach(api):
    from fastapi import Request
    from .service_control import Controller
    original_build, original_init = api.build_app, api.init_app_state

    def build(args, *a, **kw):
        app = original_build(args, *a, **kw)
        app.add_middleware(Admission)

        @app.post('/b3/control', include_in_schema=False)
        async def control(request: Request):
            body = await request.json()
            return await app.state.dcat_control.command(body.get('action'), body.get('payload', {}))
        return app

    async def initialize(engine, state, *a, **kw):
        await original_init(engine, state, *a, **kw)
        control = Controller(engine)
        await control.start()
        state.dcat_control = control
    api.build_app, api.init_app_state = build, initialize


def arguments():
    from .b3_host_entry import api_components
    api, setup, parser, flexible, validate, _ = api_components()
    setup()
    args = parser(flexible()).parse_args()
    api.configure_logging_from_args(args)
    validate(args)
    if (args.host != '127.0.0.1' or not args.enforce_eager or args.tensor_parallel_size != 2
            or getattr(args, 'uds', None) or getattr(args, 'api_server_count', 1) not in (None, 1)
            or args.worker_extension_cls != 'fault_injection.b3.service_worker.ServiceExtension'
            or os.environ.get('DCAT_SERVICE_PROFILE') != 'q4-tp2'
            or os.environ.get('VLLM_SERVER_DEV_MODE')):
        raise ValueError('SERVICE_PRIVATE_EAGER_TP2_ONLY')
    return api, args


def main():
    import uvloop
    api, args = arguments()
    attach(api)
    uvloop.run(api.run_server(args))


if __name__ == '__main__':
    main()
