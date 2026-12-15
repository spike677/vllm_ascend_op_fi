"""Opt-in vLLM general plugin and ASGI middleware. No application route is registered."""
import os
from importlib import metadata

PLUGIN = 'dcatpfi_service'
MIDDLEWARE = __name__+'.Middleware'
WORKER = 'fault_injection.b3.service_worker.ServiceExtension'
_registered = None


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def register():
    global _registered
    if os.environ.get('DCAT_SERVICE_ENABLED') != '1':
        return
    matches = list(metadata.entry_points(group='vllm.general_plugins', name=PLUGIN))
    require(len(matches)==1 and matches[0].value==__name__+':register','SERVICE_PLUGIN_COLLISION')
    from .service_engine import install
    install()
    _registered = os.getpid()


def plugin_ready():
    require(os.environ.get('DCAT_SERVICE_ENABLED') == '1' and _registered == os.getpid(),
            'SERVICE_PLUGIN_NOT_LOADED')
    return True


def validate(args):
    plugin_ready()
    from fault_injection.b3.service_profiles import PROFILES, QWEN4_VLLM_VERSION, V41_VLLM_VERSION, V41
    from .frozen_identity import version_label
    profile = PROFILES.get(os.environ.get('DCAT_SERVICE_PROFILE'))
    require(profile is not None, 'SERVICE_PROFILE')
    label = version_label(metadata.version('vllm'))
    if profile.model is V41:
        require(label['public'] == V41_VLLM_VERSION, 'SERVICE_UNREVIEWED_IMAGE')
    else:
        require(label['normalized'] == version_label(QWEN4_VLLM_VERSION)['normalized'], 'SERVICE_UNREVIEWED_IMAGE')
    require(not os.environ.get('VLLM_SERVER_DEV_MODE') and not os.environ.get('DCAT_B3_URL'),
            'SERVICE_CONFLICTING_CONTROL')
    require(args.enforce_eager and args.tensor_parallel_size == profile.tp, 'SERVICE_EAGER_OR_TP')
    require(getattr(args,'api_server_count',1) in (None,1) and getattr(args,'data_parallel_size',1)==1
            and getattr(args,'pipeline_parallel_size',1)==1 and getattr(args,'prefill_context_parallel_size',1)==1,
            'SERVICE_UNREVIEWED_FRONTEND_OR_GROUP')
    require(args.worker_extension_cls == WORKER, 'SERVICE_WORKER_EXTENSION_CONFLICT')
    middleware = list(args.middleware)
    require(middleware.count(MIDDLEWARE)==1 and middleware[-1]==MIDDLEWARE, 'SERVICE_MIDDLEWARE_ORDER')


async def initialize(app):
    from .service_control import Controller, software
    from .service_engine import boundary
    from .service_socket import LocalControl
    state = app.state
    validate(state.args)
    require(not hasattr(state,'dcat_control') and
            all(getattr(r,'path','') != '/b3/control' for r in app.routes), 'SERVICE_CONFLICTING_ROUTE')
    engine = state.engine_client
    core = await boundary(engine,'identity',None)
    require(core['plugin'] and core['sha256']==software()['sha256'], 'SERVICE_ENGINE_PLUGIN')
    controller = Controller(engine)
    await controller.start()
    require(all(x.get('plugin') and x.get('measure') == (os.environ.get('DCAT_SERVICE_MEASURE')=='isolated')
                for x in controller.identity), 'SERVICE_WORKER_PLUGIN')
    local = LocalControl(controller)
    await local.start()
    state.dcat_control = controller
    return local


class Middleware:
    """Admit business work until the response finishes. Leave native lifespan intact."""
    def __init__(self, app):
        from .service_api import Admission
        self.app = app
        self.admit = Admission(app)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'lifespan':
            if scope['type']=='http' and scope['path']=='/b3/control':
                from starlette.responses import Response
                return await Response(status_code=404)(scope, receive, send)
            return await self.admit(scope, receive, send)
        local = None

        async def events(message):
            nonlocal local
            if message['type']=='lifespan.startup.complete':
                try:
                    require(local is None, 'SERVICE_DUPLICATE_STARTUP')
                    local = await initialize(scope['app'])
                except Exception as err:
                    await send(dict(type='lifespan.startup.failed',message=str(err)[:350]))
                    raise
            await send(message)

        async def lifecycle():
            nonlocal local
            message = await receive()
            if message['type']=='lifespan.shutdown' and local is not None:
                await local.close()
                local = None
            return message

        try:
            await self.app(scope, lifecycle, events)
        finally:
            if local is not None:
                await local.close()
