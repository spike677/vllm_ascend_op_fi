"""Actual host serial ingress + installed dcat; force one rank after its real consumer."""
import argparse,hashlib,json,os,subprocess,time,traceback
from pathlib import Path
from dcatpfi_tools.serving_start import HTTPExecutor
from dcatpfi_tools.presentation import read_saved_output

def run(entry,python,row,output,mechanism,profile):
    assert mechanism=='external.row14_int8_token_post'
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    ex=HTTPExecutor('http://127.0.0.1:18947');record=dict(status='RUNNING',row=row,mechanism=mechanism,
        profile=profile,commands=[],qualification_granted=False,cycles=[])
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
    env['PATH']=str(Path(entry).parent)+':'+str(Path(python).parent)+':'+env.get('PATH','')
    def save():
        (root/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    def original(name,value):
        p=root/(name+'.json');p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        return dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def rpc(label,method,*args):
        rows=ex.collective_rpc(method,args=args)
        original(label,rows)
        assert type(rows)is list and len(rows)==2 and all(r.get('status')!='REFUSED' for r in rows),(label,rows)
        if all('rank' in r for r in rows):
            assert sorted(r['rank'] for r in rows)==[0,1],(label,'RANK_IDENTITY_MISMATCH')
            rows=sorted(rows,key=lambda r:r['rank'])
        return rows
    def suite(label,action,payload=None):
        return rpc(label,'demoncat_deployment_control',action,payload or {},'v2-example')
    seq=0
    def command(action,expected=0):
        nonlocal seq
        seq+=1;label=f'{seq:03d}-{action}';started=time.monotonic()
        noauto=action in ('inject','clean')
        from control_observation import snapshot,unchanged
        if noauto:before=snapshot()
        try:p=subprocess.run([entry,action+' '+mechanism],env=env,capture_output=True,timeout=240)
        finally:
            if noauto:
                checked=unchanged(before);original(label+'-no-auto',checked)
                assert checked['status']=='PASSED',checked['status']
        (root/(label+'.stdout')).write_bytes(p.stdout);(root/(label+'.stderr')).write_bytes(p.stderr)
        record['commands'].append(dict(label=label,returncode=p.returncode,seconds=time.monotonic()-started));save()
        body=read_saved_output(p.stdout.decode());original(label,body)
        assert p.returncode==expected,(label,p.returncode,p.stdout[-2000:],p.stderr[-2000:])
        return body
    def infer(label,trace=False):
        if trace:rpc(label+'-trace-start','b2_trace','trace_start')
        try:
            payload=dict(model='acceptance',prompt='What is 2 + 2? Reply only with the number.',temperature=0,seed=42,max_tokens=4)
            response=subprocess.run(['curl','--silent','--show-error','--fail','--unix-socket','/run/dcatpfi/current/inference.sock','-H','Content-Type: application/json','--data-binary',json.dumps(payload),'http://localhost/v1/completions'],capture_output=True,timeout=180)
            assert response.returncode==0,(response.returncode,response.stdout,response.stderr)
            reply=json.loads(response.stdout)
            original(label+'-http',reply)
            assert reply['usage']['completion_tokens']==4
        finally:
            if trace:observed=rpc(label+'-trace','b2_trace','trace_stop')
        if trace:
            for r in observed:
                assert len(r['hidden'])==len(r['logits'])==4
            return [{k:r[k] for k in ('rank','hidden','logits')} for r in observed]
        return reply
    def same(a,b):
        assert a==b,'FULL_HIDDEN_LOGITS_NOT_EXACT'
    active=False;armed=False
    save()
    try:
        ids=rpc('installed','b2_installed_identity')
        job=json.loads((root.parent/'source/job.json').read_bytes())
        assert all(r['implementation_runtime_sha256']==job['runtime_sha256'] for r in ids)
        ready=json.loads((root.parent/'service/ready.json').read_bytes())
        assert ready['business_routes'][mechanism]['transport']=='HOST_UNIX_PROXY'
        original('business-route',ready['business_routes'])
        suite('select','select',dict(mechanism=mechanism))
        # No permit: rejection leaves no binding and no request is sent.
        command('inject',4);suite('negative-audit','audit')
        suite('permit','permit',dict(attempt='b2-row14-active-failure',source_sha=job['implementation_sha256']))
        baseline=infer('baseline',True);same(baseline,infer('repeat',True))
        command('inject');active=True
        rpc('forced-arm','b2_forced_failure','arm',dict(mechanism=mechanism,ranks=[1],point='after_consumer'));armed=True
        infer('forced-request')
        fired=rpc('forced-proof','b2_forced_failure','query',{})
        assert fired[1]['fired'] and fired[1]['real_consumer_completed'] and not fired[0]['fired']
        queried=command('query')
        def objects(value):
            if isinstance(value,dict):
                yield value
                for v in value.values():yield from objects(v)
            elif isinstance(value,list):
                for v in value:yield from objects(v)
        failures=[v for v in objects(queried) if v.get('item_status')=='FAILED' and v.get('recovery_required')is False]
        assert any([r.get('classification') for r in f.get('ranks',[])]==['B','B'] for f in failures),'HOST_RECOVERY_B_UNPROVEN'
        actual_id=json.loads((root/'forced-request-http.json').read_bytes())['id']
        assert any(f.get('affected_request_ids')==[actual_id] for f in failures),'HOST_REQUEST_FAILURE_JOIN_UNPROVEN'
        archives=[v['archive'] for v in objects(queried) if isinstance(v.get('archive'),dict) and 'sha256' in v['archive']]
        assert archives,'SETTLEMENT_ARCHIVE_REQUIRED'
        archive=Path(archives[0]['path']);raw=archive.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==archives[0]['sha256']
        (root/'forced-settlement.tar.gz').write_bytes(raw)
        original('forced-settlement-archive',archives[0])
        rpc('forced-remove','b2_forced_failure','remove',{});armed=False
        command('clean');active=False
        same(baseline,infer('forced-off',True));same(baseline,infer('forced-health',True))
        suite('forced-audit','audit')
        from control_observation import health
        original('forced-health-http',health(ex.base))
        for cycle,count in enumerate((31,1,1)):
            command('inject');active=True
            fault=None
            for i in range(count):
                if i==0:fault=infer(f'cycle{cycle}-fault{i}',True)
                else:infer(f'cycle{cycle}-fault{i}')
                if (i+1)%5==0:command('query')
            assert fault!=baseline,'NO_MEASURED_LOGITS_OR_HIDDEN_EFFECT'
            command('query');command('clean');active=False
            same(baseline,infer(f'cycle{cycle}-off',True));same(baseline,infer(f'cycle{cycle}-health',True))
            audit=suite(f'cycle{cycle}-audit','audit')
            assert all(all(r.get(k)==0 for k in ('leases','owners','bindings','wrappers')) for r in audit)
            record['cycles'].append(dict(index=cycle,requests=count,status='PASSED'));save()
        suite('remove-permit','cleanup');suite('final-audit','audit')
        record['status']='PASSED_AWAIT_REVIEW'
    except Exception:
        record.update(status='FAILED',error=traceback.format_exc())
    finally:
        if armed:
            try:rpc('failure-forced-remove','b2_forced_failure','remove',{})
            except Exception:record['trigger_cleanup_error']=traceback.format_exc()
        if active:
            try:command('clean');active=False
            except Exception:record['fault_cleanup_error']=traceback.format_exc()
        try:suite('end-remove-permit','cleanup')
        except Exception:record['permit_cleanup_error']=traceback.format_exc()
        record['active_at_end']=active;save()
        originals={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
        (root/'SHA256.json').write_text(json.dumps(originals,indent=2)+'\n')
    return 0 if record['status']=='PASSED_AWAIT_REVIEW' else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for name in ('entry','python','output','mechanism','profile'):p.add_argument('--'+name,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
