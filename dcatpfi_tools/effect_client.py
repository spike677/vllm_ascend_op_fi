"""Local-only native effect client shared by dcat and the registry."""
import hashlib
import http.client
import json
import os
import re
import secrets
import shlex
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .effect_distribution import NAMES, NAN, require
from .effect_worker import PROTOCOL

LEVELS = ('low', 'medium', 'high')
_CONFIG = '.config/dcat/accuracy_injection_effects.json'
_PHASES = ('idle', 'ready', 'refused', 'active', 'clean', 'uncertain')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'EFFECT_DUPLICATE_KEY')
        result[key] = value
    return result


def _load(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)
    require(isinstance(data, dict) and set(data) <= {'default','effects'}, 'EFFECT_CONFIG')
    target = data['default']
    require(isinstance(target, dict) and set(target) == {'model','port'}
            and type(target['port']) is int and 0 < target['port'] < 65536
            and isinstance(target['model'], str) and target['model'].strip(), 'EFFECT_TARGET')
    levels = dict.fromkeys(NAMES, 'high')
    settings = data.get('effects', {})
    require(isinstance(settings, dict), 'EFFECT_LEVELS')
    for name, option in settings.items():
        require(name in levels and isinstance(option,dict) and set(option)=={'level'}
                and option['level'] in LEVELS, 'EFFECT_LEVEL')
        levels[name] = option['level']
    return target, levels


def _request(port, msg=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=40)
    try:
        if msg is None:
            conn.request('GET', '/v1/models')
        else:
            body = json.dumps(dict(method='dcat_effect',args=[json.dumps(msg,separators=(',',':'))],timeout=30))
            conn.request('POST', '/collective_rpc', body, {'Content-Type':'application/json'})
        resp = conn.getresponse()
        require(resp.status==200, 'EFFECT_HTTP_'+str(resp.status))
        data = resp.read(1048577)
        require(len(data)<=1048576, 'EFFECT_RPC_SIZE')
        obj = json.loads(data, object_pairs_hook=_unique)
        require(isinstance(obj,dict), 'EFFECT_RPC_FORMAT')
        return obj
    finally:
        conn.close()


def _members(rows):
    by_rank = {r['rank']:r for r in rows}
    first = rows[0]
    world, width, size = first['world'], len(first['tp']), len(first['dp'])
    require(width*size == len(world) == len(set(world)) and width and size
            and len(by_rank) == len(rows) and set(by_rank)<=set(world)
            and all(type(k) is int and k>=0 for k in world), 'EFFECT_WORLD')
    groups = {}
    for r in rows:
        k, tp, dp, engine = r['rank'], r['tp'], r['dp'], r['engine']
        require(r['world']==world and type(engine) is int and 0<=engine<size
                and len(tp)==len(set(tp))==width and len(dp)==len(set(dp))==size
                and set(dp)<=set(world) and dp[engine]==k and set(tp)&set(dp)=={k}
                and groups.setdefault(engine,tp)==tp and set(tp)<=set(by_rank)
                and all(by_rank[i]['engine']==engine for i in tp)
                and re.fullmatch('[0-9a-f]{32}',r['boot']), 'EFFECT_MEMBER')
    if set(by_rank)==set(world):
        for r in rows:
            column = r['tp'].index(r['rank'])
            require(r['dp']==[groups[i][column] for i in range(size)], 'EFFECT_DP_COLUMN')
        return 'all_groups'
    require(set(groups)=={0} and len(rows)==width, 'EFFECT_INCOMPLETE')
    return 'first_group_only'


def review(msg, reply, expected=None):
    results = reply['results']
    require(isinstance(results,list) and results, 'EFFECT_NO_RESPONSE')
    rows = [json.loads(r,object_pairs_hook=_unique) if isinstance(r,str) else r for r in results]
    require(all(isinstance(r,dict) and r['protocol']==PROTOCOL for r in rows),'EFFECT_PROTOCOL')
    errors = [str(r.get('reason','EFFECT_REFUSED')) for r in rows if r['ok'] is not True]
    if errors:
        return dict(confirmation='failed',reason=errors,workers=rows)
    require(all(r['receipt']==msg['receipt'] for r in rows), 'EFFECT_RECEIPT')
    scope = _members(rows)
    first = rows[0]
    key = {k:first[k] for k in ('generation','effect','level')}
    phase = first['phase']
    require(phase in _PHASES and all(r['model']==msg['model'] and r['action']==msg['action']
            and r['phase']==phase and all(r[k]==v for k,v in key.items()) for r in rows),
            'EFFECT_REPLY_MISMATCH')
    if phase!='idle':
        require(key['effect'] in (*NAMES,NAN) and key['level'] in LEVELS
                and re.fullmatch('[0-9a-f]{32}',key['generation']), 'EFFECT_KEY')
    if expected is not None:
        require(key==expected['key'] and all(expected['members'].get(str(r['rank']))==_identity(r)
                for r in rows), 'EFFECT_GENERATION')
    action = msg['action']
    if action!='query':
        require(all(msg[k]==v for k,v in key.items()) and phase in {
            'prepare':('ready','active'), 'inject':('active',), 'clean':('clean',)
        }[action], 'EFFECT_PHASE')
    if phase=='active':
        require(all(r['attached'] is True and not r.get('sampling_error')
                    and r['vocab']==first['vocab'] and r['runner']==first['runner']
                    and r['rare_candidates']==first['rare_candidates'] and r.get('eos_guard')==first.get('eos_guard') and
                    r.get('pool',{}).get('pool_sha256')==first.get('pool',{}).get('pool_sha256') for r in rows),
                'EFFECT_INACTIVE')
    if phase=='clean':
        require(not any(r.get('attached') or r.get('pending') for r in rows), 'EFFECT_ATTACHED')
    # TP duplicates and sharded samplers have different ownership. Never sum
    # worker counters or extrapolate them to a hidden engine.
    return dict(confirmation=scope,phase=phase,receipt=msg['receipt'],**key,workers=rows)


def _identity(r):
    return [r[k] for k in ('boot','engine','tp','dp','world')]


@contextmanager
def _receipt(target):
    base = Path.home()/'.local/state/dcat/effects'
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    slot = hashlib.sha256(json.dumps(target,sort_keys=True).encode()).hexdigest()
    path = base/(slot+'.json')
    with path.with_suffix('.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield path


def _save(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent,mode='w',delete=False) as f:
        json.dump(obj,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def _run(target, action, name, level, path):
    port, model = target['port'],target['model']
    aliases = _request(port)['data']
    require(sum(entry['id']==model for entry in aliases)==1, 'EFFECT_ALIAS')
    state = json.loads(path.read_text()) if path.exists() else None
    def rpc(op, record=None):
        msg = dict(protocol=PROTOCOL,model=model,action=op,receipt=secrets.token_hex(16))
        if op!='query':
            msg.update(record['key'])
        return review(msg,_request(port,msg),record)

    if action=='query':
        result = rpc('query')
        if result['confirmation']=='failed':
            return result
        require(result['phase']=='idle' or result['effect']==name,'EFFECT_NAME')
        result['same_operation'] = bool(state and state['key']['generation']==result['generation']
            and all(state['members'].get(str(r['rank']))==_identity(r) for r in result['workers']))
        if state and result['generation']==state['key']['generation']:
            require(result['same_operation'], 'EFFECT_BOOT_DRIFT')
        return result
    if action=='clean':
        require(state and state['key']['effect']==name, 'EFFECT_NO_OWNED_OPERATION')
        return rpc('clean', state)
    observed = rpc('query')
    if observed['confirmation']=='failed':
        return observed
    members = {str(r['rank']):_identity(r) for r in observed['workers']}
    if observed['phase'] in ('ready','active'):
        require(state and state['members']==members and state['key']==dict(
            generation=observed['generation'],effect=name,level=level), 'EFFECT_BUSY')
    else:
        require(observed['phase'] in ('idle','clean'), 'EFFECT_CLEAN_REQUIRED')
        generation = f'{time.time_ns():016x}'+secrets.token_hex(8)
        state = dict(key=dict(generation=generation,effect=name,level=level),members=members)
        _save(path,state)
    try:
        result = rpc('prepare',state)
        if result['confirmation']!='failed':
            result = rpc('inject',state)
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
        result = dict(confirmation='unknown',reason=_error(exc))
    if result['confirmation'] in ('failed','unknown'):
        # Compensation uses the original key. It cannot remove a newer effect.
        result.update(generation=state['key']['generation'], effect=name)
        try:
            result['cleanup'] = rpc('clean',state)
        except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
            result['cleanup'] = dict(confirmation='unknown',reason=_error(exc))
    return result


def _error(exc):
    label = str(exc)
    return label if re.fullmatch('EFFECT_[A-Z0-9_]+',label) else type(exc).__name__


def route(argv, registry=False):
    from .records import unsection
    args = list(argv)
    if len(args)==1 and not registry:
        try:
            args = shlex.split(args[0])
        except ValueError:
            return None
    path = Path.home()/_CONFIG
    isolated = not any(os.environ.get(k) for k in (
        'DCAT_SERVICE_ENABLED','DCAT_SERVICE_SOCKET','DCAT_DEDICATED_TASK',
        'DCAT_DEDICATED_DP','DCAT_B3_URL'))
    listing = args==['list','--effects'] or (args==['list'] and isolated and path.is_file())
    name = unsection(args[1]) if len(args)>1 else ''
    if not listing and not name.startswith('effect.'):
        return None
    action = args[0]
    name = None if listing else name
    try:
        require(isolated, 'EFFECT_SEPARATE_CLIENT')
        target, levels = _load(path)
        if name==NAN:
            # Only by explicit name. Never part of an ordinary effects sweep.
            levels[NAN]='high'
        if listing or action=='show' and len(args)==2 and name in levels:
            result = dict(protocol=PROTOCOL,target=target,levels=('high',) if name==NAN else LEVELS,
                          configured={n:l for n,l in levels.items() if not name or n==name})
        else:
            verbs = ({'enable':'inject','status':'query','disable':'clean'} if registry else
                     {'inject':'inject','query':'query','clean':'clean'})
            require(action in verbs and name in levels and len(args)==2, 'EFFECT_COMMAND')
            with _receipt(target) as path:
                result = _run(target,verbs[action],name,levels[name],path)
        result.update(command=action)
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
        result = dict(command=action,effect=name,confirmation='unknown',reason=_error(exc))
    print(json.dumps(result,ensure_ascii=False))
    return {'all_groups':0,'first_group_only':3,None:0}.get(result.get('confirmation'),4)
