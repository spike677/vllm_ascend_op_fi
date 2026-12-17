"""Read-only vllm serve lifecycle. No engine patch, control listener or trial authority."""
import json
import os
from pathlib import Path

WORKER = __name__ + '.ReadOnlyWorker'
MIDDLEWARE = __name__ + '.Discovery'
ALLOWED = {'identity': set(), 'resolve': {'boots', 'names'}, 'status': {'boots'}}


def check(ok, reason):
    if not ok:
        raise ValueError('READ_ONLY_' + reason)


def environment(env):
    check(env.get('DCAT_SERVICE_PROFILE') and
          not any(k.startswith('DCAT_SERVICE_') and k != 'DCAT_SERVICE_PROFILE'
                  for k in env) and not env.get('VLLM_SERVER_DEV_MODE') and
          not env.get('DCAT_B3_URL'), 'CONTROL_ENV')
    plugins = env.get('VLLM_PLUGINS', '').split(',')
    check(all(s.strip() for s in plugins) and
          'dcatpfi_service' not in [s.strip() for s in plugins], 'PLUGIN_SELECTION')


def unarmed():
    environment(os.environ)
    from vllm.v1.engine.core import EngineCoreProc
    from . import service_native
    check(not hasattr(EngineCoreProc, 'dcat_service_boundary') and
          service_native._registered is None, 'ENGINE_EXTENSION')


class ReadOnlyWorker:
    """No transition handler is exposed. Use the installed identity and selector."""
    def dcat_service(self, stage, data):
        check(stage in ALLOWED and type(data) is dict and set(data) == ALLOWED[stage],
              'OPERATION')
        unarmed()
        from fault_injection.b3.service_worker import ServiceExtension
        check(getattr(self, '_dcat_binding', None) is None and
              getattr(self, '_dcat_tap', None) is None, 'WORKER_BUSY')
        row = ServiceExtension.dcat_service(self, stage, data)
        if row.get('ok') and stage == 'status':
            from fault_injection.b3.service_visual_cache import worker
            key = self._dcat_service_identity['runtime']['model_role']
            try:
                row['encoder'] = worker(self.model_runner, {'qkv':'q4', 'index_query':'v41'}[key])
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                row['encoder'] = dict(unavailable=type(exc).__name__ + ' ' + str(exc)[:140])
        return row


def validate(args):
    check(args.worker_extension_cls == WORKER and list(args.middleware).count(MIDDLEWARE) == 1
          and 'dcatpfi_tools.service_native.Middleware' not in args.middleware, 'ENTRIES')
    check(args.enforce_eager and getattr(args, 'api_server_count', 1) in (None, 1) and
          args.data_parallel_size == args.pipeline_parallel_size == 1, 'FRONTEND_OR_GROUP')


async def snapshot(controller, names):
    rows = await controller.rpc('resolve', names=list(names))
    status = await controller.rpc('status')
    check(all(x.get('ok') is True for x in rows + status) and
          [x['rank'] for x in rows] == [x['rank'] for x in status] == list(controller.members)
          and all(x['binding'] is None and x['report'] == dict(idle=True, pins=0)
                  and x['trace'] is None for x in status), 'GROUP_OR_ACTIVE')
    for row in rows:
        check(set(row['sites']) == set(names) and
              all('permit' not in site and site.get('reason') for site in row['sites'].values()),
              'UNEXPECTED_AUTHORITY')
    return dict(members=controller.members, identity=controller.identity, sites=rows, status=status,
                plugin=False, bindings=False, qualification_granted=False, calls_observed=False)


def save(folder, phase, record):
    check(folder.is_absolute() and folder.resolve() == folder and folder.is_dir(), 'FOLDER')
    with (folder / ('discovery-' + phase + '.json')).open('x', encoding='utf8') as out:
        json.dump(record, out, sort_keys=True, ensure_ascii=False)


async def discover(app):
    unarmed()
    from .service_control import Controller, RECIPES
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    validate(app.state.args)
    check(not hasattr(app.state, 'dcat_control') and
          not any(getattr(r, 'path', '') == '/b3/control' for r in app.routes), 'ADMIN')
    controller = Controller(app.state.engine_client)
    await controller.start()
    check(all(x['plugin'] is False and x['measure'] is False for x in controller.identity),
          'WORKER_MODE')
    mode = os.environ.get('DCAT_DISCOVERY_SCOPE', 'catalogue')
    check(mode in ('catalogue', 'image'), 'SCOPE')
    names = PATCH_NAMES if mode == 'image' else tuple(RECIPES)
    folder = Path(os.environ['DCAT_DISCOVERY_DIR'])
    save(folder, 'startup', await snapshot(controller, names))
    return folder, controller, names


class Discovery:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'lifespan':
            return await self.app(scope, receive, send)
        session = None

        async def events(message):
            nonlocal session
            if message['type'] == 'lifespan.startup.complete':
                try:
                    check(session is None, 'DUPLICATE_START')
                    session = await discover(scope['app'])
                except Exception as exc:
                    await send(dict(type='lifespan.startup.failed', message=str(exc)[:256]))
                    raise
            await send(message)

        async def lifecycle():
            message = await receive()
            if message['type'] == 'lifespan.shutdown' and session is not None:
                folder, controller, names = session
                # Native shutdown must run even if a worker already went away.
                try:
                    unarmed()
                    record = await snapshot(controller, names)
                except Exception as exc:
                    record = dict(error=type(exc).__name__ + ' ' + str(exc)[:256],
                                  qualification_granted=False)
                try:
                    save(folder, 'shutdown', record)
                except (OSError, TypeError, ValueError):
                    import logging
                    logging.getLogger(__name__).exception('Discovery shutdown report unavailable')
            return message

        await self.app(scope, lifecycle, events)
