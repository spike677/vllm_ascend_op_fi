"""T0--T10 real CLI/API checks, recording originals rather than synthetic success."""
import json, os, subprocess, sys, time
from pathlib import Path
from kit import HERE, cli, http_call, load_ready, save, sha, validate_audit

from dcatpfi_tools.presentation import read_saved_output

def saved(result):
    return read_saved_output(result.stdout.decode('utf8'))

PROMPT='Sort 3, 1, 2 in ascending order. Reply with only the numbers.'


def request(ctx,*,tokens=4,prompt=PROMPT,logprobs=True):
    body=dict(model='acceptance',prompt=prompt,temperature=0,seed=42,max_tokens=tokens)
    if logprobs:body['logprobs']=5
    return http_call(ctx,'POST','/v1/completions',body)

def choice(value):
    return [{k:r.get(k) for k in ('text','logprobs','token_ids','finish_reason')} for r in value['choices']]

def clean(ctx,name):
    p,_=cli(ctx,'clean '+name,name);r=saved(p)
    evidence=r['recovery']['recovery']
    if not all(evidence.get(k)is True for k in ('bytes_restored','resources_zero','canary_exact','restored')):
        raise ValueError('KIT_RECOVERY_INCOMPLETE')
    if len(json.dumps(saved(p),ensure_ascii=False).encode())>=256*1024:raise ValueError('KIT_CLEAN_BOUND_EXCEEDED')
    return r

def case(ctx,name,*,tokens=4):
    cli(ctx,'show '+name,name);before=request(ctx,tokens=tokens);active=False;failure=None
    try:
        cli(ctx,'inject '+name,name);active=True
        fault=request(ctx,tokens=tokens)
        p,_=cli(ctx,'query '+name,name);view=saved(p)
        if len(json.dumps(saved(p),ensure_ascii=False).encode())>=256*1024:raise ValueError('KIT_QUERY_BOUND_EXCEEDED')
        closed=clean(ctx,name);active=False;after=request(ctx,tokens=tokens)
        audit=http_call(ctx,'GET','/audit');validate_audit(audit)
        if choice(before)!=choice(after):raise ValueError('KIT_OFF_NOT_EXACT:'+name)
        effect=choice(before)!=choice(fault)
        evidence=dict(mechanism=name,baseline=before,fault=fault,health=after,query=view,clean=closed,audit=audit,
            effect_observed=effect,off_exact=True,qualification_granted=False)
        save(ctx.root/('case-'+name+'.json'),evidence)
        if not effect:raise ValueError('KIT_EFFECT_NOT_OBSERVED:'+name)
        ctx.report(name+' effect observed; clean=0; OFF exact; audit=0; qualification unchanged')
        return evidence
    except BaseException as error:failure=error;raise
    finally:
        if active:
            try:clean(ctx,name)
            except Exception as error:
                ctx.report('cleanup failed '+repr(error)+'; retain isolation, inspect recovery_required')
                if failure is None:raise

def t0(ctx):
    ctx.command([ctx.c['NPU_SMI'],'info'],label='npu-smi')
    ctx.command(['docker','image','inspect','--format','{{.Id}}',ctx.c['IMAGE']],label='image-id')
    script="""import hashlib,json,importlib.metadata as m,pathlib
root=pathlib.Path('/model');paths=[root/'config.json',root/'quant_model_description.json']+sorted(root.glob('*.safetensors.index.json'))
assert all(p.is_file() for p in paths) and len(paths)>=3,'MODEL_IDENTITY_FILES_MISSING'
print(json.dumps({'versions':{n:m.version(n) for n in ('vllm','vllm-ascend','torch','torch-npu')},'model_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},indent=2))
"""
    ctx.command(['docker','exec',ctx.c['SERVICE_NAME'],'python','-c',script],label='software-model-identity')
    ctx.command(['docker','exec',ctx.c['SERVICE_NAME'],'bash','-lc','cat /usr/local/Ascend/cann/version.cfg'],expected=None,label='cann-version-original')

def t1(ctx):
    cli(ctx,'show 18.variance_under4');cli(ctx,'inject 99.unknown',expected=(4,));cli(ctx,'inject 18.api_half 1',expected=(2,))

def t2(ctx):
    ready=load_ready(ctx);name='18.variance_under4';p,_=cli(ctx,'list fault',name)
    text=json.dumps(saved(p),ensure_ascii=False)
    if 'PRODUCT_REGISTERED' not in text:raise ValueError('KIT_SESSION_MODE_MISSING')
    if ctx.c['EXPECT_ENVIRONMENT'] not in text:raise ValueError('KIT_ENVIRONMENT_HEADER_MISMATCH')
    records=json.loads((Path(ctx.c['RELEASE'])/'registration/formal-registry.json').read_bytes())['records']
    if len(records)!=49 or len(ready['product_sockets'])!=49:raise ValueError('KIT_49_ITEM_SCOPE')
    table=[]
    for record in records:
        n=record['l3']['mechanism'];available=n in ready['capabilities']
        p,original=cli(ctx,'show '+n,n,expected=(0,) if available else (4,))
        reasons=ready['unavailable'].get(n,[])
        row=dict(mechanism=n,availability='AVAILABLE' if available else 'NOT_APPLICABLE',reason=reasons,show=original,
            environment=ready['capabilities'][n][0]['environment_status'] if available else None)
        table.append(row);ctx.report('T2 '+n+' '+row['availability']+' '+','.join(reasons))
    expected=HERE/'expected/environment-applicability-49.json'
    save(ctx.root/'availability-49.json',dict(items=table,expected_sha256=sha(expected),
        comparison='Actual live target/source/range and configured profile take precedence over the preliminary table',qualification_granted=False))

def t6(ctx):
    n='18.api_half';cli(ctx,'inject '+n,n)
    try:cli(ctx,'inject '+n,n,expected=(4,))
    finally:clean(ctx,n)
    cli(ctx,'clean '+n,n,expected=(4,));cli(ctx,'inject 99.unknown',n,expected=(4,));cli(ctx,'inject '+n+' 1',n,expected=(2,))
    unavailable=load_ready(ctx)['unavailable']
    if not unavailable:raise ValueError('KIT_REAL_NOT_APPLICABLE_NEGATIVE_REQUIRED')
    n=next(iter(unavailable));p,_=cli(ctx,'inject '+n,n,expected=(4,))
    if 'MECHANISM_NOT_APPLICABLE' not in json.dumps(saved(p),ensure_ascii=False):raise ValueError('KIT_NOT_APPLICABLE_REASON_MISSING')
    validate_audit(http_call(ctx,'GET','/audit'))

def t7(ctx):
    n='18.api_half';before=request(ctx);cli(ctx,'inject '+n,n);active=True
    try:
        for i in range(30):
            request(ctx,logprobs=False)
            ctx.report('T7 request '+str(i+1)+'/30')
        p,_=cli(ctx,'query '+n,n);view=saved(p)['result']
        if len(json.dumps(saved(p),ensure_ascii=False).encode())>=256*1024 or view['completed_requests']!=30 or not view['counts']['complete']:
            raise ValueError('KIT_CONTINUOUS_QUERY_BOUND_OR_COUNT')
        closed=clean(ctx,n);active=False;after=request(ctx);audit=http_call(ctx,'GET','/audit');validate_audit(audit)
        if choice(before)!=choice(after):raise ValueError('KIT_CONTINUOUS_OFF_NOT_EXACT')
        save(ctx.root/'T7-continuous.json',dict(requests=30,query_bytes=len(json.dumps(saved(p),ensure_ascii=False).encode()),query=view,clean=closed,off_exact=True,audit=audit))
        ctx.report('T7 query bytes='+str(len(json.dumps(saved(p),ensure_ascii=False).encode()))+' clean=0 audit=0 OFF exact')
    finally:
        if active:clean(ctx,n)

def t8(ctx):
    n='18.variance_under4';env=dict(os.environ,DCAT_EFFECT_SOCKET=ctx.c['SOCKET_ROOT']+'/effect.sock')
    def measure(action):return ctx.command([Path(ctx.c['VENV'])/'bin/dcatpfi-effect',action,n,'--output',ctx.root/('T8-'+action+'.json')],env=env,label='effect-'+action)
    measure('baseline');cli(ctx,'inject '+n,n)
    try:measure('measure')
    finally:clean(ctx,n)
    measure('report');d=json.loads((ctx.root/'T8-report.json').read_bytes())
    ctx.report('T8 measured values only '+json.dumps(d['result']['summary'],ensure_ascii=False))

def t9(ctx):
    for name in load_ready(ctx)['capabilities']:case(ctx,name)

def t10(ctx):
    from kit import rollback,Context,start_service
    rollback(ctx)
    c=dict(ctx.c,CARDS=ctx.c['TP4_CARDS'],ROOT=str(ctx.root/'tp4'),SOCKET_ROOT=ctx.c['SOCKET_ROOT']+'-tp4',SERVICE_NAME=ctx.c['SERVICE_NAME']+'-tp4')
    if len(c['CARDS'].split(','))!=4:raise ValueError('KIT_TP4_REQUIRES_FOUR_DEVICES')
    child=Context(c);child.state['steps']['host_setup']={'status':'PASSED','reference':str(ctx.state_path)};child.persist()
    # P5-B.1 may refuse before creating a session; preserve the actual reason.
    try:
        start_service(child)
        for name in load_ready(child)['product_sockets']:cli(child,'show '+name,name,expected=None)
        cli(child,'list fault',next(iter(load_ready(child)['product_sockets'])),expected=None)
        result='STARTED_READ_ONLY_NO_INJECTION'
    except Exception as error:result='STARTUP_RESULT:'+repr(error)
    finally:
        child.state['wrapper_existed']=False;rollback(child)
    ctx.report('T10 '+result+'; valid P5-B.1 startup observation, not TP4 qualification')

def run(ctx,action):
    actions={'T0':t0,'T1':t1,'T2':t2,'T3':lambda c:case(c,'18.variance_under4',tokens=32),
        'T4':lambda c:case(c,'external.row14_int8_token_post'),'T5':lambda c:case(c,'external.module_input_gain'),
        'T6':t6,'T7':t7,'T8':t8,'T9':t9,'T10':t10}
    if action not in actions:raise ValueError('KIT_UNKNOWN_ACTION')
    if action.startswith('T') and int(action[1:]) in range(1,8):
        previous='T'+str(int(action[1:])-1)
        if ctx.state['steps'].get(previous,{}).get('status')!='PASSED':raise ValueError('KIT_PREVIOUS_STEP_REQUIRED:'+previous)
    return actions[action](ctx)
