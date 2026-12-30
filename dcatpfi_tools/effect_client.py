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

from .effect_distribution import FINITE, NAMES, NAN, SCRIPTS, require
from .effect_worker import PROTOCOL

LEVELS = ('low', 'medium', 'high')
_CONFIG = '.config/dcat/accuracy_injection_effects.json'
_PHASES = ('idle', 'ready', 'refused', 'active', 'stopping', 'clean', 'uncertain')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'EFFECT_DUPLICATE_KEY')
        result[key] = value
    return result


def _load(path, *, scopes=None, policy=None):
    data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)
    require(isinstance(data, dict) and set(data) <= {'default','effects','allow_speculative_nan'}
            and type(data.get('allow_speculative_nan', False)) is bool, 'EFFECT_CONFIG')
    if policy is not None:
        policy['allow_speculative_nan'] = data.get('allow_speculative_nan', False)
    target = data['default']
    require(isinstance(target, dict) and set(target) == {'model','port'}
            and type(target['port']) is int and 0 < target['port'] < 65536
            and isinstance(target['model'], str) and target['model'].strip(), 'EFFECT_TARGET')
    levels = dict.fromkeys(NAMES, 'high')
    # Defaults apply only to a newly requested finite operation. A receipt
    # without a scope predates body isolation and must remain generation.
    if scopes is not None:
        scopes.update(dict.fromkeys(FINITE,'auto'))
    settings = data.get('effects', {})
    require(isinstance(settings, dict), 'EFFECT_LEVELS')
    for name, option in settings.items():
        require(name in FINITE and isinstance(option,dict) and set(option)<={'level','scope'}
                and option.get('level','high') in LEVELS, 'EFFECT_LEVEL')
        scope=option.get('scope','auto')
        require(scope in ('generation','body','auto') and option,'EFFECT_SCOPE')
        if scopes is not None:
            scopes[name]=scope
        levels[name] = option.get('level','high')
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


def _local(scopes, path):
    """Select a transport once. Never retry a failed local transaction over HTTP."""
    from fault_injection.b3.bindings.config import settings
    from .service_socket import call
    cfg = settings()
    if cfg is None or ('DCAT_CONFIG' not in os.environ and not cfg.current.exists()
                       and not cfg.socket.exists()):
        target, levels = _load(path, scopes=scopes)
        return target, levels, None, None
    info = call('effect', {})
    require(info['exit_code'] == 0, info.get('code','EFFECT_TARGET_DRIFT'))
    run = info['run']
    require(cfg.directory().name == run, 'EFFECT_TARGET_DRIFT')
    target, levels = info['target'], dict.fromkeys(NAMES, 'high')
    scopes.update(dict.fromkeys(FINITE, 'auto'))
    if path.is_file():
        requested, levels = _load(path, scopes=scopes)
        require(requested['port'] == target['port'] and requested['model'] in info['aliases'],
                'EFFECT_TARGET_DRIFT')
        target = requested

    def request(port, msg=None):
        require(port == target['port'] and cfg.directory().name == run, 'EFFECT_TARGET_DRIFT')
        if msg is None:
            return dict(data=[dict(id=n) for n in info['aliases']])
        reply = call('effect', dict(run=run, port=port, message=msg))
        if reply.get('exit_code') == 4 and reply.get('state_unchanged') is True:
            return reply
        require(reply['exit_code'] == 0, reply.get('code','EFFECT_BROADCAST_UNCONFIRMED'))
        require(reply['run'] == run and _members(reply['results']) == 'all_groups', 'EFFECT_INCOMPLETE')
        return reply
    return target, levels, request, info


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


def _matching_operation(record, key, rows, confirmation):
    if not record or record['key']!=key:
        return False
    known=record['members']
    current={str(r['rank']):_identity(r) for r in rows}
    # DP can initially expose only the first engine. A later complete
    # observation must include all pinned boots and the same nonce everywhere.
    if confirmation=='all_groups':
        return all(current.get(rank)==identity for rank,identity in known.items())
    return all(known.get(rank)==identity for rank,identity in current.items())


def _unsafe_failure(msg, rows, expected):
    if not expected or msg['action'] not in ('clean','quiesce'):
        return False
    unsafe=('EFFECT_OWNER','EFFECT_RESTORE','EFFECT_BINDING_DRIFT','EFFECT_CONNECTOR_DRIFT')
    for row in rows:
        if row.get('ok') is not False or row.get('reason') not in unsafe:
            continue
        rank=row.get('rank')
        known=expected['members'].get(str(rank))
        if (known and type(rank) is int and sum(r.get('rank')==rank for r in rows)==1
                and known==[row.get(k) for k in ('boot','engine','tp','dp','world')]
                and all(row.get(k)==msg[k] for k in ('model','action','receipt'))
                and row.get('scope','generation')==expected['key'].get('scope','generation')
                and all(row.get(k)==v==msg.get(k) for k,v in expected['key'].items())):
            return True
    return False


def review(msg, reply, expected=None):
    results = reply['results']
    require(isinstance(results,list) and results, 'EFFECT_NO_RESPONSE')
    rows = [json.loads(r,object_pairs_hook=_unique) if isinstance(r,str) else r for r in results]
    require(all(isinstance(r,dict) and r['protocol']==PROTOCOL for r in rows),'EFFECT_PROTOCOL')
    errors = [str(r.get('reason','EFFECT_REFUSED')) for r in rows if r['ok'] is not True]
    if errors:
        result=dict(confirmation='failed',reason=errors,workers=rows)
        if _unsafe_failure(msg,rows,expected):
            result['recovery']='RESTART_REQUIRED'
        return result
    require(all(r['receipt']==msg['receipt'] for r in rows), 'EFFECT_RECEIPT')
    scope = _members(rows)
    first = rows[0]
    key = {k:first[k] for k in ('generation','effect','level')}
    # Scope belongs to the operation even if client settings change later.
    selection=first.get('scope','generation')
    require(selection in ('generation','body','auto',None) and
            all(r.get('scope','generation')==selection for r in rows),'EFFECT_SCOPE')
    require(selection is not None or first['phase']=='idle','EFFECT_SCOPE')
    require(first['effect']!=NAN or selection=='generation','EFFECT_SCOPE')
    if selection in ('body','auto'):
        key['scope']=selection
    phases={r['phase'] for r in rows}
    require(all(r['model']==msg['model'] and r['action']==msg['action']
            and all(r[k]==v for k,v in key.items()) for r in rows),'EFFECT_REPLY_MISMATCH')
    if phases<={'stopping','clean'} and 'stopping' in phases:
        phase='stopping'
        require(all(not r.get('attached') or r.get('stopped') is True for r in rows),
                'EFFECT_FENCE_REQUIRED')
    elif len(phases)>1:
        return dict(confirmation='failed',phase='unconfirmed',reason='EFFECT_PARTIAL_STATE',
                    workers=rows,**key)
    else:
        phase=first['phase']
    require(phase in _PHASES,'EFFECT_REPLY_MISMATCH')
    if phase!='idle':
        require(key['effect'] in (*FINITE,NAN) and key['level'] in LEVELS
                and re.fullmatch('[0-9a-f]{32}',key['generation']), 'EFFECT_KEY')
    if expected is not None:
        require(_matching_operation(expected,key,rows,scope), 'EFFECT_GENERATION')
    action = msg['action']
    if action!='query':
        require(msg.get('scope','generation')==selection,'EFFECT_SCOPE')
        require(all(msg[k]==v for k,v in key.items()) and phase in {
            'prepare':('ready','active'), 'inject':('active',), 'quiesce':('stopping','clean'), 'clean':('clean',)
        }[action], 'EFFECT_PHASE')
    if phase in ('ready','active'):
        require(all(r['attached'] is (phase=='active') and not r.get('sampling_error')
                    and r['vocab']==first['vocab'] and r['runner']==first['runner']
                    and r['rare_candidates']==first['rare_candidates'] and r.get('eos_guard')==first.get('eos_guard') and
                    r.get('sampling',{}).get('channel_policy')==first.get('sampling',{}).get('channel_policy')
                    and r.get('pool',{}).get('pool_sha256')==first.get('pool',{}).get('pool_sha256') for r in rows),
                'EFFECT_INACTIVE')
        if action in ('prepare','inject'):
            for r in rows:
                policy=r.get('sampling',{}).get('channel_policy',{}).get('policy')
                if selection=='auto':
                    require(policy in ('auto','unclassified_native') or
                            (policy is None and r['runner']=='MRv1'),'EFFECT_SCOPE')
                else:
                    require((policy=='confirmed_body')==(selection=='body')
                            and policy!='auto','EFFECT_SCOPE')
    if phase=='clean':
        require(all(r.get('attached') is False and type(r.get('pending')) is int
                    and r['pending']==0 for r in rows), 'EFFECT_ATTACHED')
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


def acknowledge_stop(port, msg, rows):
    """Close a local retry record using the exact independently observed stop.

    For the isolated verifier after it has reconciled the entire control log
    and final readback with the launch roster. No RPC, no change to past CLI results.
    """
    target=dict(model=msg['model'],port=port)
    with _receipt(target) as path:
        require(path.exists(), 'EFFECT_NO_OWNED_OPERATION')
        state=json.loads(path.read_text())
        require(state.get('closing') and msg['action']=='clean'
                and msg['protocol']==PROTOCOL and state.get('stop_receipt')==msg['receipt']
                and all(msg.get(k)==v for k,v in state['key'].items())
                and msg.get('scope','generation')==state['key'].get('scope','generation'),
                'EFFECT_STOP_EVIDENCE')
        result=review(msg,dict(results=rows),state)
        require(result['confirmation']=='all_groups' and result.get('phase')=='clean',
                'EFFECT_STOP_EVIDENCE')
        state.update(closed=True,closed_by='worker_receipts')
        state.pop('before_prepare',None)
        _save(path,state)


def _preflight(port, model, observed, key, request=None):
    """Read-only across *all* engines, even when HTTP can only return DP0."""
    msg = dict(protocol=PROTOCOL,model=model,action='preflight',receipt=secrets.token_hex(16),**key)
    checked = [key[k] for k in ('generation','effect','level')]+[key.get('scope','generation')]
    previous = {r['rank']:r for r in observed['workers']}
    reply = (request or _request)(port,msg)
    if reply.get('state_unchanged') is True and reply.get('exit_code') == 4:
        return dict(confirmation='failed',reason=reply['code'],stage='preflight',
                    prepare_sent=False,inject_sent=False)
    require('results' in reply, reply.get('code','EFFECT_NO_RESPONSE'))
    rows = reply['results']
    require(isinstance(rows,list) and rows,'EFFECT_NO_RESPONSE')
    rows = [json.loads(r,object_pairs_hook=_unique) if isinstance(r,str) else r for r in rows]
    require(all(isinstance(r,dict) for r in rows) and _members(rows)==observed['confirmation']
            and {r['rank'] for r in rows}==previous.keys(), 'EFFECT_INCOMPLETE')
    for row in rows:
        old = previous[row['rank']]
        require(all(row[k]==msg[k] for k in ('protocol','model','action','receipt'))
                and row.get('checked')==checked and _identity(row)==_identity(old)
                and all(row[k]==old[k] for k in ('phase','generation','effect','level','scope'))
                and row.get('attached',False) is False and row.get('pending',0)==0,
                'EFFECT_REPLY_MISMATCH')
    if all(r['ok'] is True and r['reason'] is None for r in rows):
        return None
    reason = rows[0]['reason']
    require(reason in ('EFFECT_DIAGNOSTIC_SEPARATE_INSTANCE','EFFECT_DECODING_MODE',
                       'EFFECT_SCOPE','EFFECT_BODY_UNAVAILABLE') and
            all(r['ok'] is False and r['reason']==reason for r in rows),'EFFECT_PREFLIGHT_UNCERTAIN')
    return dict(confirmation='failed',reason=[reason]*len(rows),workers=rows,**key,
                stage='preflight',coverage=observed['confirmation'],receipt=msg['receipt'],
                prepare_sent=False,inject_sent=False)


def _run(target, action, name, level, path, *, scope=None, request=None):
    local = request is not None
    request = request or _request
    if scope is None:
        scope='auto' if name in FINITE else 'generation'
    port, model = target['port'],target['model']
    aliases = request(port)['data']
    require(sum(entry['id']==model for entry in aliases)==1, 'EFFECT_ALIAS')
    state = json.loads(path.read_text()) if path.exists() else None
    previous = state
    def rpc(op, record=None):
        msg = dict(protocol=PROTOCOL,model=model,action=op,receipt=secrets.token_hex(16))
        if op!='query':
            msg.update(record['key'])
            if op=='clean' and record.get('before_prepare'):
                msg['cancel_missing']=record['before_prepare']
        reply=request(port,msg)
        if local and reply.get('state_unchanged') is True:
            return dict(confirmation='failed',reason=reply['code'],workers=[],state_unchanged=True)
        try:
            return review(msg,reply,record)
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            if not (record and record.get('fence') and op in ('quiesce','query','clean')):
                raise
            # Preserve who replied without accepting an incomplete roster.
            unconfirmed=[json.loads(x,object_pairs_hook=_unique) if isinstance(x,str) else x
                         for x in reply['results']]
            return dict(confirmation='failed',reason=_error(exc),workers=unconfirmed)

    def cleanup(record):
        # Persist the stop intent before the RPC. A crash, hidden DP or a
        # dropped reply must not let the next inject replace the only key.
        record['closing']=True
        _save(path,record)
        result=stop(record)
        if result.get('confirmation')=='all_groups' and result.get('phase')=='clean':
            record['closed']=True
            record.pop('before_prepare',None)
            _save(path,record)
        else:
            result['retry_same_generation']=True
            if result.get('confirmation')=='first_group_only':
                if result.get('phase')=='clean':
                    record['stop_receipt']=result['receipt']
                    _save(path,record)
                result['missing']=sorted(set(result['workers'][0]['world'])-
                                         {r['rank'] for r in result['workers']})
        return result

    def stop(record):
        if not record.get('fence'):
            return rpc('clean',record)
        # One quiesce broadcast per attempt. It is sticky across client loss.
        # Only read status while native asynchronous work finishes. Never
        # hold the scheduler in a wait loop or resend a destructive action.
        last=None
        def incomplete(reason,rows,proof=None):
            seen={str(w.get('rank')) for w in rows if isinstance(w,dict)}
            return dict(confirmation='failed',phase='unconfirmed',reason=reason,
                        workers=rows,missing=sorted(set(record['members'])-seen),
                        retry_same_generation=True,**record['key'],
                        **({'recovery':proof['recovery']} if proof and 'recovery' in proof else {}))
        try:
            last=rpc('quiesce',record)
            deadline=time.monotonic()+15.0
            for attempt in range(151):
                if last['confirmation']=='failed':
                    return incomplete(last['reason'],last['workers'],last)
                require(last['phase'] in ('clean','stopping'),'EFFECT_FENCE_REQUIRED')
                waiting=[]
                for w in last['workers']:
                    kv=w.get('transfer',{})
                    if w.get('pending') or kv.get('pending'):
                        waiting.append(dict(rank=w['rank'],reason='EFFECT_BUSY' if
                            w.get('pending') else kv.get('guard_error') or 'EFFECT_TRANSFER_PENDING'))
                if not waiting:
                    break
                remaining=deadline-time.monotonic()
                if attempt==150 or remaining<=0:
                    return dict(last,confirmation='failed',reason=waiting,retry_same_generation=True)
                time.sleep(min(.1,remaining))
                last=rpc('query',record)
            # The Worker rechecks the generation, the stop fence, native KV
            # and in-flight count under the sampling lock before detaching.
            result=rpc('clean',record)
            if result['confirmation']=='failed':
                return incomplete(result['reason'],result['workers'],result)
            return result
        except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
            return dict(incomplete(_error(exc),[]),last_observation=last)

    if action=='query':
        result = rpc('query')
        if result['confirmation']=='failed':
            return result
        require(result['phase']=='idle' or result['effect']==name,'EFFECT_NAME')
        key={k:result[k] for k in ('generation','effect','level','scope') if k in result}
        result['same_operation']=_matching_operation(state,key,result['workers'],result['confirmation'])
        if state and state.get('closing') and not state.get('closed'):
            result['stop_unconfirmed']=True
        if state and result['generation']==state['key']['generation']:
            require(result['same_operation'], 'EFFECT_BOOT_DRIFT')
        return result
    if action=='clean':
        require(state and state['key']['effect']==name, 'EFFECT_NO_OWNED_OPERATION')
        return cleanup(state)
    observed = rpc('query')
    if observed['confirmation']=='failed':
        return observed
    members = {str(r['rank']):_identity(r) for r in observed['workers']}
    selection={'scope':scope} if scope!='generation' else {}
    if state and not state.get('closed'):
        old_boots={x[0] for x in state['members'].values()}
        fresh=(observed['confirmation']=='all_groups' and observed['phase']=='idle'
               and not old_boots.intersection(x[0] for x in members.values()))
        # An all-idle replacement is a new instance, never proof that the
        # former service was clean. A mixed boot or partial view is not enough.
        if not fresh:
            require(not state.get('closing') and (observed['phase'] in ('ready','active')
                    or (observed['phase']=='clean' and observed['confirmation']=='all_groups'
                        and _matching_operation(state,{k:observed[k] for k in
                            ('generation','effect','level','scope') if k in observed},
                            observed['workers'],observed['confirmation']))), 'EFFECT_CLEAN_REQUIRED')
    check_only = False
    if observed['phase'] in ('ready','active'):
        require(state and state['members']==members and state['key']==dict(
            generation=observed['generation'],effect=name,level=level,**selection)
            and observed.get('scope','generation')==scope, 'EFFECT_BUSY')
    else:
        require(observed['phase'] in ('idle','clean'), 'EFFECT_CLEAN_REQUIRED')
        generation = f'{time.time_ns():016x}'+secrets.token_hex(8)
        state = dict(key=dict(generation=generation,effect=name,level=level,**selection),members=members)
        if all(r.get('cancel_missing_supported') is True for r in observed['workers']):
            prior=([observed[k] for k in ('generation','effect','level')]+
                   [observed.get('scope','generation')] if observed['phase']=='clean' else None)
            state['before_prepare']=dict(phase=observed['phase'],key=prior,
                                         boots={k:v[0] for k,v in members.items()})
        # A real prepare can leave an invisible engine ready even when
        # every visible worker refused. Never infer its state from DP0.
        check_only = (local or observed['confirmation']=='first_group_only' or name==NAN or
                      observed['effect']==NAN or scope=='body') and all(
            r.get('preflight_supported') is True for r in observed['workers'])
    try:
        if check_only:
            refusal = _preflight(port,model,observed,state['key'],request)
            if refusal:
                return refusal  # The previous receipt is still untouched.
        _save(path,state)
        result = rpc('prepare',state)
        if result.get('state_unchanged') and state is not previous:
            # Precision may win the lock between preflight and prepare.
            # Only an authenticated refusal *before broadcast* has this flag.
            _save(path,previous or dict(state, closed=True, prepare_sent=False))
            return result
        if result['confirmation']!='failed':
            if result['confirmation']=='all_groups':
                state.pop('before_prepare',None)
            if any(r.get('sampling',{}).get('target')=='apply_sampling_params'
                   for r in result['workers']):
                state['fence']=True
            # Persist before the first write, including lost inject replies.
            _save(path,state)
            result = rpc('inject',state)
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
        result = dict(confirmation='unknown',reason=_error(exc))
    if result['confirmation'] in ('failed','unknown'):
        # Compensation uses the original key. It cannot remove a newer effect.
        result.update(generation=state['key']['generation'], effect=name)
        try:
            result['cleanup'] = cleanup(state)
        except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
            result['cleanup'] = dict(confirmation='unknown',reason=_error(exc))
    return result


def _error(exc):
    label = str(exc)
    return label if re.fullmatch('EFFECT_[A-Z0-9_]+|SERVICE_[A-Z0-9_]+|PRECISION_[A-Z0-9_]+|RESTART_REQUIRED',label) else type(exc).__name__


def route(argv, registry=False):
    from .records import selector
    args = list(argv)
    if len(args)==1 and not registry:
        try:
            args = shlex.split(args[0])
        except ValueError:
            return None
    # Match the legacy dcat list alias before choosing a control transport.
    if not registry and args==['list','fault']:
        args=['list']
    path = Path.home()/_CONFIG
    isolated = not any(os.environ.get(k) for k in (
        'DCAT_SERVICE_ENABLED','DCAT_SERVICE_SOCKET','DCAT_DEDICATED_TASK',
        'DCAT_DEDICATED_DP','DCAT_B3_URL'))
    listing = args==['list','--effects'] or (args==['list'] and isolated and path.is_file())
    name = selector(args[1]) if len(args)>1 else ''
    if not listing and not name.startswith('effect.'):
        return None
    action = args[0]
    name = None if listing else name
    try:
        require(isolated, 'EFFECT_SEPARATE_CLIENT')
        scopes={}
        target, levels, request, info = _local(scopes, path)
        if name in SCRIPTS:
            levels.setdefault(name,'high')
        if name==NAN:
            # Only by explicit name. Never part of an ordinary effects sweep.
            levels[NAN]='high'
        if listing or action=='show' and len(args)==2 and name in levels:
            result = dict(protocol=PROTOCOL,target=target,levels=('high',) if name==NAN else LEVELS,
                          optional_scripts=SCRIPTS,
                          scopes={n:scopes.get(n,'generation') for n in levels if not name or n==name},
                          configured={n:l for n,l in levels.items() if not name or n==name})
        else:
            verbs = ({'enable':'inject','status':'query','disable':'clean'} if registry else
                     {'inject':'inject','query':'query','clean':'clean'})
            require(action in verbs and name in levels and len(args)==2, 'EFFECT_COMMAND')
            with _receipt(target) as path:
                result = _run(target,verbs[action],name,levels[name],path,
                              scope=scopes.get(name,'generation'),request=request)
        if info:
            result.update(transport='control.sock',run=info['run'])
            if args == ['list']:
                result['precision'] = info['precision']
        result.update(command=action)
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError,IndexError) as exc:
        result = dict(command=action,effect=name,confirmation='unknown',reason=_error(exc))
    if action in ('clean','disable'):
        result['all_stopped']=(result.get('confirmation')=='all_groups' and result.get('phase')=='clean')
        result['assurance']='injection_stop_only'
    print(json.dumps(result,ensure_ascii=False))
    return {'all_groups':0,'first_group_only':3,None:0}.get(result.get('confirmation'),4)
