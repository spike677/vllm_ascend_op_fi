"""C01/C02: current bindings, real injection, exact c22 output comparison.

The first fault case is the normal product's internal M2 validation request.
It is not replayed: deterministic per-call recipes keep their c22 call order.
No counter reset, synthetic PASS, math change or raw enable bypass is used.
"""
import hashlib
import json
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

import contract_readonly_window as w
from contract_foundation_window import zero
from m_inject_review import registry_arguments

C22_SHA='72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458'
NAMES=('activation.swiglu_precision','mlp.contribution_loss','norm.output_gain',
       'projection.nonfinite','norm.variance_over','norm.variance_under',
       'activation.bitflip_sign','activation.bitflip_exponent','activation.zero',
       'activation.random','activation.precision','activation.nan','activation.inf')


def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(row):
    return dict(choices=[dict(index=c['index'],text=c.get('text'),message=c.get('message'),
        finish_reason=c.get('finish_reason')) for c in row['choices']],
        nonfinite=row['nonfinite'],hashes=sorted(row['hashes'],key=lambda v:v['rank']))


def from_m2(value):
    body=value['output']
    hashes=[]
    for rank in body['logits']:
        assert len(rank['requests'])==1 and rank['requests'][0]['index']==[0]
        hashes.append(dict(rank=rank['rank'],steps=[s['logits_sha256'] for s in rank['requests'][0]['steps']]))
    return normalized(dict(choices=body['choices'],nonfinite=body['nonfinite'],hashes=hashes))


def originals():
    parent=w.BASE/'rc1-acceptance-20261206'
    result={}
    for name in NAMES:
        root=parent/('a06' if name=='activation.precision' else 'a19')/'daily-comparison'/name.replace('.','_')
        review=load(root/'review.json')
        assert review['status']=='PASSED' and review['mode']=='daily' and review['source_manifest_sha256']==C22_SHA,name
        stages={};requests={}
        for stage in ('baseline','fault','restored'):
            stages[stage]=[normalized(row) for row in load(root/stage/'summary.json')]
            assert len(stages[stage])==16,name
            requests[stage]=[]
            for i in range(8):
                for count in (4,8):
                    path=root/stage/(str(i)+'-'+str(count)+'.request.json')
                    body=load(path);body.pop('request_id',None)
                    assert body['max_tokens']==count and body['seed']==42 and body['temperature']==0
                    requests[stage].append(body)
        assert requests['baseline']==requests['fault']==requests['restored'],'C22_REQUEST_DRIFT'
        result[name]=dict(root=str(root),review_sha256=sha(root/'review.json'),requests=requests['baseline'],
            stages=stages,originals_sha256={str(p.relative_to(root)):sha(p) for p in root.rglob('*.json')})
    return result


def rpc(action,payload=None,timeout=180):
    rows=w.request('/collective_rpc',dict(method='demoncat_b3',args=[action,payload or {}],timeout=timeout-10),timeout=timeout)['results']
    assert sorted(r['rank'] for r in rows)==[0,1] and all(r['ok'] for r in rows),rows
    return rows


def control(action,payload=None):
    value=w.request('/b3/control',dict(action=action,payload=payload or {}),timeout=180)
    assert value['exit_code']==0,value
    return value


def cli(folder,verb,name=None):
    cmd=['docker','exec','-e','DCAT_B3_OPERATIONS=/evidence/cli-operations','-e',
        'DCAT_B3_URL=http://127.0.0.1:'+str(w.PORT),w.CONTAINER,'dcatpfi-b3-registry']+registry_arguments(verb,name)
    started=time.monotonic()
    run=subprocess.run(cmd,capture_output=True,text=True,timeout=300)
    (folder/(verb+'.stdout')).write_text(run.stdout);(folder/(verb+'.stderr')).write_text(run.stderr)
    pointers=[line[10:] for line in run.stdout.splitlines() if line.startswith('JSON_FILE=')]
    assert len(pointers)==1,('CLI_RECEIPT_PATH',run.stdout,run.stderr)
    receipt=w.ROOT/pathlib.Path(pointers[0]).relative_to('/evidence')
    value=load(receipt)
    w.save(str(folder.relative_to(w.ROOT))+'/'+verb+'.json',dict(response=value,command=cmd,
        returncode=run.returncode,receipt_sha256=sha(receipt),seconds=time.monotonic()-started))
    assert run.returncode==value['exit_code']==0,value
    return value


def generate(folder,label,original):
    folder.mkdir(parents=True,exist_ok=True)
    rpc('measurement',dict(enabled=True))
    body=dict(original,request_id='b-module-'+uuid.uuid4().hex)
    rel=str(folder.relative_to(w.ROOT))+'/'
    w.save(rel+label+'.request.json',body)
    started=time.monotonic();response=w.request('/v1/completions',body,timeout=300)
    w.save(rel+label+'.response.json',response)
    rows=rpc('evidence',dict(request_id='cmpl-'+body['request_id']))
    w.save(rel+label+'.evidence.json',rows)
    hashes=[]
    for row in rows:
        requests=row['value']['requests']
        assert len(requests)==1 and next(iter(requests)).startswith('cmpl-'+body['request_id']+'-0')
        steps=next(iter(requests.values()))
        assert steps and all(s['request_row_join'] and s['logits_sha256'] for s in steps)
        hashes.append(dict(rank=row['rank'],steps=[s['logits_sha256'] for s in steps]))
    assert hashes[0]['steps']==hashes[1]['steps'],'RANK_LOGITS_DIFFER'
    value=normalized(dict(choices=response.get('choices',[]),hashes=hashes,nonfinite=response.get('status')=='NONFINITE_RESULT'))
    w.save(rel+label+'.review.json',dict(result=value,seconds=time.monotonic()-started))
    return value


def stop_capture(label):
    rows=rpc('module_contract_stop');w.save(label+'-capture-summary.json',rows)
    maximum=max(r['value']['page_count'] for r in rows)
    for index in range(maximum):
        w.save(label+'-capture-page-%05d.json'%index,rpc('module_contract_page',{'index':index}))
    assert all(r['value']['review']['status']=='OBSERVED' for r in rows),[
        dict(rank=r['rank'],review=r['value']['review']) for r in rows]
    return rows


def checks(name,record):
    folder=w.ROOT/'items'/name.replace('.','_');folder.mkdir(parents=True)
    w.state('ITEM_RUNNING',item=name,phase='baseline')
    cli(folder,'show',name)
    stages={}
    stages['baseline']=[generate(folder/'baseline',str(i),body) for i,body in enumerate(record['requests'])]
    assert stages['baseline']==record['stages']['baseline'],'C22_BASELINE_DIFFER:'+name
    active=False
    try:
        w.state('ITEM_RUNNING',item=name,phase='inject')
        enabled=cli(folder,'inject',name);active=True;w.STATE['fault_active']=True
        assert enabled['verification']['status']=='HIT_AND_CONSUMER_PROVEN'
        stages['fault']=[from_m2(enabled['verification']['fault'])]
        assert stages['fault'][0]==record['stages']['fault'][0],'C22_INTERNAL_FIRST_FAULT_DIFFER:'+name
        # Internal M2 request is fault case0. Continue case1 without replaying
        # case0 or changing per-call deterministic random selection counters.
        rpc('module_contract_start',{'phase':'fault'})
        stages['fault'].append(generate(folder/'fault','1',record['requests'][1]))
        stop_capture(name.replace('.','_')+'-fault')
        for i,body in enumerate(record['requests'][2:],2):
            w.state('ITEM_RUNNING',item=name,phase='fault',case=i)
            stages['fault'].append(generate(folder/'fault',str(i),body))
        status=cli(folder,'query',name)
        for r in status['ranks']:
            targets=r['value']['targets']
            assert targets and r['ok'] and not r['value']['failure']
            assert all(t['applied']==t['consumed'] and t['applied']>0 and t['failed']==0 for t in targets),'CONSUMER_COUNT'
        assert stages['fault']==record['stages']['fault'],'C22_FAULT_DIFFER:'+name
    finally:
        if active:
            cli(folder,'clean',name);active=False;w.STATE['fault_active']=False
    w.state('ITEM_RUNNING',item=name,phase='restored')
    stages['restored']=[generate(folder/'restored',str(i),body) for i,body in enumerate(record['requests'])]
    assert stages['restored']==stages['baseline']==record['stages']['restored'],'C22_RESTORED_DIFFER:'+name
    audit=rpc('audit');zero(audit);w.save(str(folder.relative_to(w.ROOT))+'/audit.json',audit)
    assert any(a!=b for a,b in zip(stages['baseline'],stages['fault'])),'NO_EFFECT'
    result=dict(status='PASSED',source_manifest_sha256=w.STATE['source_manifest_sha256'],c22_source_manifest_sha256=C22_SHA,
        stages=stages,actual_fault_recovery=True,full_logits_equal_to_c22=True,all_rank_audit_zero=True,qualification_granted=False)
    w.save(str(folder.relative_to(w.ROOT))+'/review.json',result)
    w.STATE.setdefault('completed',[]).append(name);w.state('ITEM_PASSED',item=name)


def main(candidate='ca15',window='ca15-module-w12'):
    w.CANDIDATE=w.BASE/'v11-contracts-20261207'/candidate
    w.ROOT=w.BASE/'v11-contracts-20261207'/window
    w.CONTAINER='dcat-contract-'+window;w.PORT=18974
    w.STATE.update(read_only=False,injection_allowed=True,container=w.CONTAINER,completed=[],fault_active=False)
    w.ROOT.mkdir(exist_ok=False);w.state('PRECHECK')
    assert shutil.disk_usage('/home').free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
    npu=w.command(['npu-smi','info'],'npu-before.txt')
    assert all('No running processes found in NPU %s'%i in npu for i in (2,5)),'NPU_NOT_IDLE'
    with socket.socket() as check:check.bind(('127.0.0.1',w.PORT))
    receipt=load(w.CANDIDATE/'no-device.json');assert receipt['status']=='PASSED' and receipt['skipped']==0
    old=w.BASE/'v11-contracts-20261207/ca14-binding-w11'
    launch=[s.replace(str(old),str(w.ROOT)).replace(str(old.parent/'ca14'),str(w.CANDIDATE))
        .replace('dcat-contract-ca14-binding-w11',w.CONTAINER) for s in load(old/'launch.json')]
    script=(old/'launch.sh').read_text()
    records=originals();w.save('c22-originals.json',records)
    first=records[NAMES[0]]['requests'][0]
    assert all(r['requests'][0]==first for r in records.values()),'VALIDATION_FIRST_REQUEST_DIVERGED'
    internal=dict(first);internal.pop('return_token_ids',None)
    # return_token_ids is an output presentation field; model inputs unchanged.
    sys.path.insert(0,str(w.CANDIDATE/'source'))
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    selected={r['public_name']:n for n,r in REGISTRY['recipes'].items() if r['public_name'] in NAMES}
    validation=dict(schema='dcat.inject-validation.v1',profiles={'text':dict(endpoint='completion',timeout_seconds=120,request=internal)},
        recipes={selected[n]:'text' for n in NAMES})
    digest=w.save('validation.json',validation)
    script=script.replace('cd /tmp\n','export DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json\nexport DCAT_B3_VALIDATION_SHA256='+digest+'\ncd /tmp\n')
    (w.ROOT/'launch.sh').write_text(script);w.save('launch.json',launch)
    w.state('STARTING',source_manifest_sha256=receipt['source_manifest_sha256'])
    with (w.ROOT/'server.log').open('w') as log:
        process=subprocess.Popen(launch,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                assert process.poll() is None,'SERVER_EXITED'
                try:
                    if w.request('/health',timeout=5) is not None:break
                except json.JSONDecodeError:
                    break  # vLLM healthy endpoint returns an empty HTTP200 body.
                except (urllib.error.URLError,TimeoutError):pass
                w.state('STARTING');time.sleep(5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            w.save('bootstrap.json',control('list'))
            generate(w.ROOT/'startup','warmup',first)
            foundation=control('foundation_check');w.save('foundation-check.json',foundation)
            assert foundation['binding_granted']
            rpc('module_contract_start',{'phase':'baseline'})
            generate(w.ROOT/'startup','module-baseline',first)
            stop_capture('baseline')
            w.save('module-bind.json',control('module_contract_bind'))
            catalogue=cli(w.ROOT,'list');w.save('catalogue-after-binding.json',catalogue)
            for row in catalogue['ranks']:
                shared=row['value']['shared_contracts']
                assert shared['bound_contracts']==6
                allowed={name for name,value in shared['public_names'].items() if value['allowed']}
                assert allowed==set(NAMES),('UNEXPECTED_UNLOCK',allowed)
            w.state('MODULE_BOUND',bound_contracts=6,open_names=13,name_states=shared['name_states'])
            for name in NAMES:checks(name,records[name])
            audit=rpc('audit');zero(audit);w.save('audit-final.json',audit)
            w.save('readiness.json',w.request('/b3/readiness'))
            w.state('PASSED',bound_contracts=6,open_names=13,c22_bitwise_equal=True,actual_fault_recovery=True)
        except BaseException as error:
            w.state('FAILED',error=type(error).__name__+':'+str(error))
            try:w.save('failure-status.json',rpc('status',timeout=35))
            except Exception as failure:w.save('failure-status-error.json',dict(error=repr(failure)))
            if w.STATE.get('fault_active'):
                try:
                    w.save('failure-clean.json',control('clean'))
                    w.STATE['fault_active']=False
                    zero(rpc('audit'))
                except Exception as failure:w.save('failure-clean-error.json',dict(error=repr(failure),recovery_required=True))
        finally:
            w.command(['docker','stop','--time','30',w.CONTAINER],'stop.txt',timeout=60)
            process.wait(timeout=30)
            w.state(w.STATE['status'],window_closed=True,isolation_removed=True)
            w.command(['npu-smi','info'],'npu-after.txt')
    w.save('SHA256SUMS.json',{str(p.relative_to(w.ROOT)):sha(p) for p in w.ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    if w.STATE['status']!='PASSED':raise SystemExit(1)


if __name__=='__main__':main(*sys.argv[1:])
