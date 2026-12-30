"""Read-only vllm serve lifecycle. No engine patch, control listener or trial authority."""
import asyncio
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
    check(env.get('DCAT_DISCOVERY_FINAL') in (None, 'before_stop'), 'FINAL_MODE')
    plugins = env.get('VLLM_PLUGINS', '').split(',')
    check(all(s.strip() for s in plugins) and
          'dcatpfi_service' not in [s.strip() for s in plugins], 'PLUGIN_SELECTION')


def unarmed():
    environment(os.environ)
    from vllm.v1.engine.core import EngineCoreProc
    from . import service_native
    check(not hasattr(EngineCoreProc, 'dcat_service_boundary') and
          service_native._registered is None, 'ENGINE_EXTENSION')


def projection_start(worker, identity):
    """No failure in a single model family suppresses discovery of unrelated roles."""
    from fault_injection.b3.service_projection_binding import bind
    if hasattr(worker, '_dcat_projection_cache'):
        return
    try:
        load_config=getattr(worker.model_runner.vllm_config,'load_config',None)
        if not identity.get('model_release') and getattr(load_config,'load_format',None)=='dummy':
            cache = bind(worker.model_runner,identity,identity['boot'],development_dummy=True)
        else:
            cache = bind(worker.model_runner,identity,identity['boot'])
        failure = None
    except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,OSError) as exc:
        cache = None
        failure = type(exc).__name__+' '+str(exc)[:160]
    worker._dcat_projection_cache = (cache,failure)
    if cache is not None and cache.profile=='v41':
        from fault_injection.b3.service_v41_links import AttentionLinks
        try:
            links = AttentionLinks(cache,worker.model_runner,identity)
            reason = None
        except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,IndexError) as exc:
            links = None
            reason = str(exc)[:150]
        worker._dcat_projection_attention = (links,reason)


def projection_sites(worker, names, row):
    cache,failure = worker._dcat_projection_cache
    identity = worker._dcat_service_identity
    if cache is not None:
        try:
            report = cache.view(worker.model_runner,identity,identity['boot'])
        except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,OSError) as exc:
            failure = type(exc).__name__+' '+str(exc)[:160]
            if cache.profile=='v41':
                worker._dcat_projection_attention = (None,failure)
        else:
            row['projection_inventory'] = report
            from fault_injection.b3.service_expert_storage import bound_footprint
            report['expert_storage'] = bound_footprint(cache)
            if identity.get('replica') and cache.expert_formats:
                from fault_injection.b3.service_expert_storage import bound_expert_slots
                try:
                    config = worker.model_runner.vllm_config.model_config.hf_text_config
                    report['expert_slots'] = bound_expert_slots(cache,identity,report['binding'],config)
                except (AttributeError,ValueError,RuntimeError,TypeError,KeyError,IndexError) as exc:
                    report['expert_slots'] = dict(reason=str(exc)[:120] or type(exc).__name__)
            if cache.expert_formats=={'W8A8_DYNAMIC'}:
                from fault_injection.b3.service_expert_w8 import scope
                report['expert_storage']['w8']=scope(cache)
            if cache.profile=='v41':
                if identity.get('replica') and identity.get('tp'):
                    from fault_injection.b3.service_v41_links import query_footprint
                    try:
                        report['query_storage'] = query_footprint(
                            cache,len(identity['tp']),report['binding'])
                    except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,IndexError) as exc:
                        report['query_storage'] = dict(reason=type(exc).__name__+' '+str(exc)[:128],
                                                       control_enabled=False)
                links,reason = worker._dcat_projection_attention
                if links is not None:
                    try:
                        report['attention'] = links.view(worker.model_runner,identity)
                    except (ValueError,RuntimeError,KeyError,TypeError,AttributeError,IndexError) as exc:
                        reason = str(exc)[:150]
                        worker._dcat_projection_attention = (None,reason)
                if reason is not None:
                    report['attention'] = dict(reason=reason, routing_observed=False,
                                               consumption_proven=False, qualification_granted=False)
    for name in names:
        site = dict(candidate_only=False, reason=failure or 'READ_ONLY_PROJECTION_INVENTORY')
        if not failure:
            site.update(binding=report['binding'],manifest=report['manifest'],selection=report['selection'],
                        declared=report['declared'],referenced=report['referenced'])
        row['sites'][name] = site


class ReadOnlyWorker:
    """No transition handler is exposed. Use the installed identity and selector."""
    def dcat_service(self, stage, data):
        check(stage in ALLOWED and type(data) is dict and set(data) == ALLOWED[stage],
              'OPERATION')
        unarmed()
        from fault_injection.b3.service_worker import ServiceExtension
        check(getattr(self, '_dcat_binding', None) is None and
              getattr(self, '_dcat_tap', None) is None, 'WORKER_BUSY')
        pc = self.model_runner.vllm_config.parallel_config
        stored = getattr(self, '_dcat_service_identity', {})
        planned = []
        if stage == 'resolve' and hasattr(self, '_dcat_projection_cache'):
            from fault_injection.b3.service_catalogue import CONTRACTS, PROJECTION
            planned = [n for n in data['names'] if n in CONTRACTS and CONTRACTS[n].role==PROJECTION]
            data = dict(data, names=[n for n in data['names'] if n not in planned])
        if pc.data_parallel_size == 2 or 'replica' in stored:
            from .service_replicas import observe
            row = observe(self, stage, data)
        else:
            check(pc.data_parallel_size == 1, 'GROUP')
            row = ServiceExtension.dcat_service(self, stage, data)
        if row.get('ok') and stage == 'identity' and os.environ.get('DCAT_DISCOVERY_SCOPE','catalogue')=='catalogue':
            projection_start(self, row['identity'])
        if row.get('ok') and planned:
            projection_sites(self, planned, row)
        if row.get('ok') and stage == 'status':
            from fault_injection.b3.service_visual_cache import worker
            key = self._dcat_service_identity['runtime']['model_role']
            try:
                row['encoder'] = worker(self.model_runner, {'qkv':'q4', 'index_query':'v41'}[key])
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                row['encoder'] = dict(unavailable=type(exc).__name__ + ' ' + str(exc)[:140])
        return row


def validate(args, *, front=None):
    expected = WORKER
    if 'DCAT_DISCOVERY_TP' in os.environ:
        from .service_tp_observer import MODE, ObserverWorker
        check(os.environ['DCAT_DISCOVERY_TP'] == MODE and 'DCAT_DISCOVERY_EP' not in os.environ
              and args.data_parallel_size == 1 and args.tensor_parallel_size == 2
              and os.environ.get('DCAT_SERVICE_PROFILE') in ('q4-tp2', 'v41-tp2-ep2')
              and os.environ.get('DCAT_DISCOVERY_FINAL') == 'before_stop'
              and os.environ.get('DCAT_DISCOVERY_SCOPE') == 'image'
              and os.environ.get('DCAT_DISCOVERY_DIR') == '/evidence', 'TP_SCOPE')
        expected = ObserverWorker.__module__ + '.ObserverWorker'
    elif os.environ.get('DCAT_DISCOVERY_EP') in ('q4-ep-scale-preflight','q4-ep-code-preflight'):
        from .service_ep_scale_preflight import ScaleWorker
        # ServeSubcommand.cmd clears api_server_count before run_server.
        # The sealed preflight must see an explicit 1. At runtime require
        # the actual single registered client, managing both local engines.
        configured=type(args.api_server_count) is int and args.api_server_count==1
        if front is not None:
            check(front['api_count']==1 and type(front['api_count']) is int
                  and type(front['api_index']) is int and front['api_index']==0
                  and front['lb']=='internal' and front['profile']=='q4' and front['width']==1
                  and type(front['port']) is int and front['port']==args.port and tuple(sorted(front['engines']))==(0,1),
                  'EP_SCALE_CLIENT')
            configured=configured or args.api_server_count is None
        check(args.data_parallel_size==2 and args.tensor_parallel_size==1
              and configured
              and args.host=='127.0.0.1' and type(args.port) is int and 0<args.port<65536 and
              os.environ.get('DCAT_SERVICE_PROFILE')=='q4' and
              os.environ.get('DCAT_DISCOVERY_FINAL')=='before_stop' and
              os.environ.get('DCAT_DISCOVERY_SCOPE')=='catalogue' and
              os.environ.get('DCAT_DISCOVERY_DIR')=='/evidence','EP_SCALE_SCOPE')
        expected = ScaleWorker.__module__ + '.ScaleWorker'
        if os.environ['DCAT_DISCOVERY_EP']=='q4-ep-code-preflight':
            from .service_ep_code_preflight import CodeWorker
            expected=CodeWorker.__module__+'.CodeWorker'
    elif 'DCAT_DISCOVERY_EP' in os.environ:
        from .service_ep_observer import MODE, ObserverWorker
        check(os.environ['DCAT_DISCOVERY_EP'] == MODE and args.data_parallel_size == 2
              and args.tensor_parallel_size == 1 and os.environ.get('DCAT_SERVICE_PROFILE') == 'q4'
              and os.environ.get('DCAT_DISCOVERY_FINAL') == 'before_stop'
              and os.environ.get('DCAT_DISCOVERY_SCOPE') == 'catalogue'
              and os.environ.get('DCAT_DISCOVERY_DIR') == '/evidence', 'EP_SCOPE')
        expected = ObserverWorker.__module__ + '.ObserverWorker'
    check(args.worker_extension_cls == expected and list(args.middleware).count(MIDDLEWARE) == 1
          and 'dcatpfi_tools.service_native.Middleware' not in args.middleware, 'ENTRIES')
    check(args.enforce_eager and args.pipeline_parallel_size == 1, 'FRONTEND_OR_GROUP')
    if args.data_parallel_size == 2:
        from fault_injection.b3.service_profiles import replica_shape
        check(getattr(args, 'enable_expert_parallel', False) is True and
              replica_shape(os.environ.get('DCAT_SERVICE_PROFILE'),
                            getattr(args, 'tensor_parallel_size', None)), 'FRONTEND_OR_GROUP')
        return
    check(args.data_parallel_size == 1 and getattr(args, 'api_server_count', 1) in (None, 1),
          'FRONTEND_OR_GROUP')


async def snapshot(controller, names, *, phase=None):
    extra = {}
    if hasattr(controller, 'front'):
        from .service_replicas import capture_id
        check(controller.api_pid==os.getpid(), 'API_PROCESS')
        extra.update(frontend=controller.front, tp_groups=controller.groups, control_enabled=False,
                     api_boot=controller.api_boot,api_pid=controller.api_pid,phase=phase,
                     operation=capture_id(controller.front,phase))
    rows = await controller.rpc('resolve', names=list(names))
    if phase=='startup' and os.environ.get('DCAT_DISCOVERY_EP')=='q4-ep-code-preflight':
        from .service_ep_code_preflight import collect
        await collect(controller,rows)
    status = await controller.rpc('status')
    check(all(x.get('ok') is True for x in rows + status) and
          [x['rank'] for x in rows] == [x['rank'] for x in status] == list(controller.members)
          and all(x['binding'] is None and x['report'] == dict(idle=True, pins=0)
                  and x['trace'] is None for x in status), 'GROUP_OR_ACTIVE')
    for row in rows:
        check(set(row['sites']) == set(names) and
              all('permit' not in site and site.get('reason') for site in row['sites'].values()),
              'UNEXPECTED_AUTHORITY')
    return dict(**extra, members=controller.members, identity=controller.identity, sites=rows, status=status,
                plugin=False, bindings=False, qualification_granted=False, calls_observed=False)


def save(folder, phase, record):
    check(folder.is_absolute() and folder.resolve() == folder and folder.is_dir(), 'FOLDER')
    if 'frontend' in record:
        from .service_replicas import capture_id
        label='before_stop' if phase=='final' else phase
        check(record.get('phase')==label and
              record.get('operation')==capture_id(record['frontend'],label),'PHASE')
    with (folder / ('discovery-' + phase + '.json')).open('x', encoding='utf8') as out:
        json.dump(record, out, sort_keys=True, ensure_ascii=False)


async def discover(app):
    unarmed()
    from .service_control import Controller, RECIPES
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    scale_probe=os.environ.get('DCAT_DISCOVERY_EP') in ('q4-ep-scale-preflight','q4-ep-code-preflight')
    if not scale_probe:
        validate(app.state.args)
    check(not hasattr(app.state, 'dcat_control') and
          not any(getattr(r, 'path', '') == '/b3/control' for r in app.routes), 'ADMIN')
    if app.state.args.data_parallel_size == 2:
        from .service_replicas import ReplicaDiscovery
        controller = ReplicaDiscovery(app.state.engine_client, app.state.args)
        if scale_probe:
            # ReplicaDiscovery pins this same frontend before the first RPC
            # and checks it before and after every subsequent observation.
            validate(app.state.args,front=controller.front)
    else:
        check(not scale_probe,'EP_SCALE_SCOPE')
        controller = Controller(app.state.engine_client)
    await controller.start()
    check(all(x['plugin'] is False and x['measure'] is False for x in controller.identity),
          'WORKER_MODE')
    mode = os.environ.get('DCAT_DISCOVERY_SCOPE', 'catalogue')
    check(mode in ('catalogue', 'image'), 'SCOPE')
    names = PATCH_NAMES if mode == 'image' else tuple(RECIPES)
    folder = Path(os.environ['DCAT_DISCOVERY_DIR'])
    if hasattr(controller, 'front'):
        check(folder.is_absolute() and folder.resolve() == folder and folder.is_dir(), 'FOLDER')
        folder = folder / ('%s-api-%d' % (controller.front['run'], controller.front['api_index']))
        folder.mkdir(mode=0o700)
    save(folder, 'startup', await snapshot(controller, names, phase='startup'))
    return folder, controller, names


def final_request(folder):
    """Bind the one-shot marker to this launch. It carries no command or arguments."""
    from hashlib import sha256
    launch = (folder / 'discovery-startup.json').read_bytes()
    return folder / ('request-final-' + sha256(launch).hexdigest())


async def before_stop(folder, controller, names):
    # The native launcher can stop EngineCore before it stops HTTP. Observe live
    # workers after the local validation driver has finished its last request.
    marker = final_request(folder)
    try:
        while not marker.exists():
            await asyncio.sleep(0.25)
        check(not marker.is_symlink() and marker.is_file() and marker.stat().st_size == 0, 'MARKER')
        unarmed()
        entry = snapshot(controller, names, phase='before_stop') if hasattr(controller,'front') else snapshot(controller,names)
        record = await asyncio.wait_for(entry, timeout=55)
        record.update(startup_sha256=marker.name.split('-')[-1], phase='before_stop')
    except Exception as exc:
        record = dict(error=type(exc).__name__ + ' ' + str(exc)[:256],
                      qualification_granted=False)
    save(folder, 'final', record)


class Discovery:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'lifespan':
            return await self.app(scope, receive, send)
        session = None
        monitor = None

        async def events(message):
            nonlocal session, monitor
            if message['type'] == 'lifespan.startup.complete':
                try:
                    check(session is None, 'DUPLICATE_START')
                    session = await discover(scope['app'])
                    if os.environ.get('DCAT_DISCOVERY_FINAL') == 'before_stop':
                        folder = session[0]
                        check(not final_request(folder).exists() and
                              not (folder / 'discovery-final.json').exists(), 'STALE_FINAL')
                        monitor = asyncio.create_task(before_stop(*session))
                except Exception as exc:
                    await send(dict(type='lifespan.startup.failed', message=str(exc)[:256]))
                    raise
            await send(message)

        async def lifecycle():
            message = await receive()
            if message['type'] == 'lifespan.shutdown' and session is not None and monitor is None:
                folder, controller, names = session
                # Native shutdown must run even if a worker already went away.
                try:
                    unarmed()
                    if hasattr(controller,'front'):
                        record = await snapshot(controller,names,phase='shutdown')
                        record['startup_sha256']=final_request(folder).name.split('-')[-1]
                    else:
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

        try:
            await self.app(scope, lifecycle, events)
        finally:
            if monitor is not None:
                monitor.cancel()
                try:
                    await monitor
                except asyncio.CancelledError:
                    pass
