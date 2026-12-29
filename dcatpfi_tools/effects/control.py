"""Cross-line admission for a single authenticated precision controller."""
import asyncio
import hashlib
import json
import os
from contextlib import contextmanager

from ..effect_distribution import require


def check_effect_idle(worker):
    state = getattr(worker, '_dcat_effect_state', None)
    if state is not None:
        last = getattr(state, 'last', {})
        require(state.phase in ('idle', 'clean') and state.hook is None
                and not getattr(state, 'attached', False) and not getattr(state, 'pending', 0)
                and not last.get('attached') and not last.get('pending', 0)
                and not last.get('transfer', {}).get('pending'), 'SERVICE_EFFECT_ACTIVE')


def check_precision_idle(worker):
    binding = getattr(worker, '_dcat_binding', None)
    require(not any(getattr(obj, k, False) for obj in (worker, binding)
                    for k in ('_dcat_restart_required', '_dcat_isolated', 'restart_required', 'isolated')),
            'RESTART_REQUIRED')
    if binding is not None:
        require(getattr(binding, 'key', None) is None and getattr(binding, 'live', None) is None
                and getattr(binding, '_prepared', None) is None and not getattr(binding, '_journal', None), 'EFFECT_PRECISION_ACTIVE')


def fingerprint(message):
    body = json.dumps(message, allow_nan=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(body.encode()).hexdigest()


@contextmanager
def authorize(control, message):
    # The controller lock permits exactly one outstanding broadcast. Only the
    # authenticated listener creates this per-request grant in the private run.
    path = control.gate.root / 'effect.rpc'
    grant = dict(run=control.service, request=fingerprint(message), boots=control.boots)
    with path.open('x', encoding='ascii') as f:
        json.dump(grant, f)
    try:
        yield
    finally:
        path.unlink()


def local_authority(worker, message):
    identity = getattr(worker, '_dcat_service_identity', None)
    require(identity and identity.get('model_release') and not os.environ.get('VLLM_SERVER_DEV_MODE'),
            'EFFECT_ISOLATED_INSTANCE_ONLY')
    from ..service_dedicated_worker import environment
    root = environment()
    require(not (root/'isolated').exists(), 'RESTART_REQUIRED')
    require((root/'open').is_file() and not (root/'hold').exists(), 'EFFECT_PRECISION_ACTIVE')
    path = root/'effect.rpc'
    require(path.is_file(), 'EFFECT_ISOLATED_INSTANCE_ONLY')
    grant = json.loads(path.read_bytes())
    require(grant['run'] == root.name and grant['request'] == fingerprint(message)
            and grant['boots'].get(str(identity['rank'])) == identity['boot'], 'EFFECT_LOCAL_AUTHORITY')
    return identity['boot']


def target(control):
    d = control.d
    names = d.engine.vllm_config.model_config.served_model_name
    if isinstance(names, str):
        names = [names]
    require(isinstance(names, list) and names and all(type(n) is str and n for n in names)
            and len(set(names)) == len(names), 'EFFECT_ALIAS')
    return dict(port=d.front['port'], model=names[0]), names


async def broadcast(control, msg):
    """One EngineCore utility call. Pin the real engine, worker boot and TP/DP grid."""
    from ..effect_client import _members
    from ..service_replicas import frontend
    from ..service_dedicated_single import frontend as single_frontend
    d = control.d
    front = single_frontend if control.single else frontend
    engines = d.front['engines']
    wire = json.dumps(msg, allow_nan=False, separators=(',', ':'))
    require(len(wire) <= 8192 and d.client is d.engine.engine_core
            and front(d.engine, d.args) == d.front, 'EFFECT_FRONTEND_DRIFT')
    utility = d.scheduler_callable()
    with authorize(control, msg):
        replies = await asyncio.wait_for(utility(
            'collective_rpc', 'dcat_effect', control.timeout, (wire,), None), control.timeout)
    require(d.client is d.engine.engine_core and front(d.engine, d.args) == d.front
            and isinstance(replies, (list, tuple)) and len(replies)==len(engines), 'EFFECT_INCOMPLETE')
    rows = []
    for engine, group in zip(engines, replies, strict=True):
        ranks = d.groups[engine]
        require(isinstance(group, (tuple, list)) and len(group)==len(ranks), 'EFFECT_INCOMPLETE')
        for row in group:
            require(type(row) is dict and row.get('rank') in ranks and row.get('engine')==engine
                    and row.get('tp')==list(ranks) and row.get('precision_boot')==control.boots[str(row['rank'])]
                    and all(row.get(k)==msg[k] for k in ('protocol','model','action','receipt')),
                    'EFFECT_REPLY_MISMATCH')
            rows.append(row)
    require(_members(rows)=='all_groups' and {r['rank'] for r in rows}==set(control.members),
            'EFFECT_INCOMPLETE')
    return sorted(rows, key=lambda r:r['rank'])


async def effect_command(control, payload):
    """Run under the same lock as precision enable/clean, including uncertain replies."""
    from ..service_control import reject
    from ..effect_worker import validate_message
    from ..effect_client import review
    from ..service_dedicated_worker import scope
    from ..b3_public_names import service_public_names
    from fault_injection.b3.bindings.config import settings, sampling_family
    from fault_injection.b3.service_model_manifest import service

    if not settings() or not control.model_release:
        return reject('EFFECT_PRECISION_CONFIG_REQUIRED')
    root = control.gate.root
    if control.gate.quarantined or (root/'isolated').exists():
        return reject('RESTART_REQUIRED')
    try:
        cfg = service(check_request=True)
        require(cfg.receipt == control.model_release and settings().directory() == root,
                'EFFECT_TARGET_DRIFT')
        require(not (root/'hold').exists() and (root/'open').is_file(), 'EFFECT_PRECISION_ACTIVE')
        default, aliases = target(control)
        if not payload:
            available = set(scope())
            names = service_public_names(model=sampling_family())
            return dict(exit_code=0, target=default, aliases=aliases, run=control.service,
                        precision=sorted(k for k,v in names.items() if v['internal_name'] in available))
        if control.current is not None:
            return reject('EFFECT_PRECISION_ACTIVE')
        require(set(payload)=={'run','port','message'} and payload['run']==control.service
                and type(payload['port']) is int and payload['port']==default['port'], 'EFFECT_TARGET_DRIFT')
        msg = payload['message']
        action, checked = validate_message(msg, aliases)
        if checked and action != 'preflight':
            key = (msg['model'], *checked)
            active = getattr(control,'_effect_key',None)
            if active is None:
                closed = getattr(control, '_effect_closed', None)
                # Lost preflight: cancel only against the exact prior key, phase
                # and per-worker boots. Workers verify this before any change.
                fresh = action == 'prepare' or (action == 'clean' and 'cancel_missing' in msg)
                require((fresh and (closed is None or key[1] > closed[1]))
                        or (action in ('quiesce','clean') and key == closed), 'EFFECT_GENERATION')
            else:
                require(key == active, 'EFFECT_BUSY')
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
        return reject(str(exc)[:120])
    if action=='prepare':
        control._effect_key = key
    try:
        rows = await broadcast(control,msg)
        reply = dict(exit_code=0, results=rows, run=control.service)
        if action=='clean':
            result = review(msg,reply)
            if result['confirmation']=='all_groups' and result['phase']=='clean':
                control._effect_closed = key
                control._effect_key = None
        return reply
    except Exception as exc:
        return dict(exit_code=5,code='EFFECT_BROADCAST_UNCONFIRMED',reason=str(exc)[:200])
