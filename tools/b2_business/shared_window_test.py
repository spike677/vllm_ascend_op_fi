"""Shared-profile acceptance through installed dcat and direct business HTTP."""
import argparse,base64,hashlib,json,os,subprocess,time,traceback,uuid
from pathlib import Path
from dcatpfi_tools.serving_start import HTTPExecutor,BATCH_CANARY_PROMPTS
from dcatpfi_tools.presentation import read_saved_output


def projection(phase,batched):
    if phase.get('observation_errors'):raise ValueError('MEASUREMENT_ASSOCIATION_FAILED')
    logits={}
    for row in phase['logits']:
        key=(row['logical_request'],row['position'])
        if key in logits:raise ValueError('DUPLICATE_LOGITS_POSITION')
        logits[key]=(row.get('sha256') or row.get('statistics',{}).get('fault_sha256'),row['prefix_sha256'])
        if not logits[key][0]:raise ValueError('FULL_LOGITS_SHA_MISSING')
    if batched:
        hidden={}
        for call in phase['hidden_calls']:
            for row in call['request_tensors']:
                key=(row['logical_request'],row['generation_position'])
                if key in hidden:raise ValueError('DUPLICATE_HIDDEN_POSITION')
                hidden[key]=row['tensors']
        if set(hidden)!=set(logits):raise ValueError('HIDDEN_LOGITS_REQUEST_JOIN_MISMATCH')
    else:hidden=phase['hidden']
    return logits,hidden


def run(entry,python,row,output,mechanism,profile):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    ex=HTTPExecutor('http://127.0.0.1:18947');job=json.loads((root.parent/'source/job.json').read_bytes())
    batch=profile=='text_1024_batch8_tokens4';visual=profile=='vision_deterministic_64_tokens4'
    tokens=16 if profile=='text_1024_tokens16' else 4
    owner='b2-shared-'+uuid.uuid4().hex
    record=dict(status='RUNNING',row=row,mechanism=mechanism,profile=profile,commands=[],qualification_granted=False)
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
    env['PATH']=str(Path(entry).parent)+':'+str(Path(python).parent)+':'+env.get('PATH','')
    def original(name,value):
        (root/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    def save():original('run',record)
    def rpc(label,method,*args):
        rows=ex.collective_rpc(method,args=args);original(label,rows)
        assert type(rows)is list and len(rows)==2 and all(r.get('status') not in ('REFUSED','MEASUREMENT_FAILED') for r in rows),(label,rows)
        if all('rank' in r for r in rows):
            assert sorted(r['rank'] for r in rows)==[0,1];rows=sorted(rows,key=lambda r:r['rank'])
        return rows
    def suite(label,action,payload=None):return rpc(label,'demoncat_deployment_control',action,payload or {},'v2-example')
    def measure(label,action,options=None):return rpc(label,'b2_measurement',owner,action,options or {})
    def command(action,expected=0):
        label=f'{len(record["commands"])+1:03d}-{action}';start=time.monotonic()
        observe=action in ('inject','clean')
        from control_observation import snapshot,unchanged
        if observe:before=snapshot()
        try:p=subprocess.run([entry,action+' '+mechanism],env=env,capture_output=True,timeout=300)
        finally:
            if observe:checked=unchanged(before);original(label+'-no-auto',checked)
        (root/(label+'.stdout')).write_bytes(p.stdout);(root/(label+'.stderr')).write_bytes(p.stderr)
        record['commands'].append(dict(label=label,exit_code=p.returncode,seconds=time.monotonic()-start));save()
        body=read_saved_output(p.stdout.decode());original(label,body)
        assert p.returncode==expected,(label,body)
        if observe:assert checked['status']=='PASSED','UNEXPECTED_AUTOMATIC_INFERENCE'
        return body
    prompt=list(BATCH_CANARY_PROMPTS) if batch else 'Sort 3, 1, 2 in ascending order. Reply with only the numbers.'
    if profile=='text_8192_tokens4':prompt=json.loads((root.parent/'source/long-prompt.json').read_bytes())
    payload=dict(model='acceptance',prompt=prompt,temperature=0,seed=42,max_tokens=tokens,min_tokens=tokens,
        ignore_eos=True,logprobs=None,return_token_ids=True,return_tokens_as_token_ids=True)
    path='/v1/completions'
    if visual:
        image='data:image/png;base64,'+base64.b64encode((root.parent/'source/image.png').read_bytes()).decode()
        payload.pop('prompt');payload['messages']=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image)),dict(type='text',text='Describe this image briefly.')])]
        path='/v1/chat/completions'
    original('request',payload)
    def infer(phase):
        measure(phase+'-begin','begin',dict(phase=phase,teacher_forcing=False))
        try:
            response=ex.post(path,payload);original(phase+'-http',response)
            choices=sorted(response['choices'],key=lambda c:c['index'])
            assert [c['index'] for c in choices]==list(range(8 if batch else 1))
            assert response['usage']['completion_tokens']==tokens*(8 if batch else 1)
        finally:rows=measure(phase+'-end','end')
        for r in rows:
            assert r['status']=='MEASUREMENT_PHASE_COMPLETE'
            assert len(r['phase']['logits'])==tokens*(8 if batch else 1)
        return rows
    active=installed=False;save()
    try:
        ids=rpc('installed','b2_installed_identity')
        assert all(r['implementation_runtime_sha256']==job['runtime_sha256'] for r in ids)
        suite('select','select',dict(mechanism=mechanism));command('show')
        command('inject',4);suite('negative-audit','audit')
        suite('permit','permit',dict(attempt=owner,source_sha=job['implementation_sha256']))
        rpc('measurement-mode','b2_measurement_mode',batch)
        measure('measurement-install','install');installed=True
        baseline=infer('baseline');repeat=infer('repeat1')
        expected=[projection(r['phase'],batch) for r in baseline]
        assert expected==[projection(r['phase'],batch) for r in repeat],'BASELINE_UNSTABLE'
        if batch:assert expected==[projection(r['phase'],True) for r in infer('repeat2')],'B8_THIRD_BASELINE_UNSTABLE'
        command('inject');active=True
        fault=infer('fault');view=command('query')['result']
        assert sorted(r['rank'] for r in view['ranks'])==[0,1]
        for rank in view['ranks']:
            counts=rank['counters']
            assert rank['state']=='KNOWN' and counts['applied']>0 and counts['consumed']>0 and counts['failed']==0,rank
        if mechanism=='18.api_half':
            from concurrent.futures import ThreadPoolExecutor
            import threading
            barrier=threading.Barrier(2)
            def simultaneous(index):
                barrier.wait(timeout=10);started=time.monotonic()
                response=ex.post(path,payload)
                return dict(index=index,started=started,ended=time.monotonic(),response=response)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(simultaneous,i) for i in range(2)]
                requests=[f.result(timeout=180) for f in futures]
            original('concurrent-http',requests)
            assert max(r['started'] for r in requests)<min(r['ended'] for r in requests),'HTTP_REQUESTS_DID_NOT_OVERLAP'
            assert len({r['response']['id'] for r in requests})==2
            assert all(r['response']['usage']['completion_tokens']==tokens for r in requests)
            command('query')
        command('clean');active=False
        for phase in ('off','health'):
            assert expected==[projection(r['phase'],batch) for r in infer(phase)],('FULL_RESTORATION_NOT_EXACT',phase)
        assert expected!=[projection(r['phase'],batch) for r in fault],'NO_MEASURED_EFFECT'
        closed=measure('measurement-close','close');installed=False
        assert all(r['retained_tensor_bytes']==0 and r['cleanup_complete'] for r in closed)
        suite('remove-permit','cleanup');audit=suite('final-audit','audit')
        assert all(all(r[k]==0 for k in ('leases','owners','bindings','wrappers')) for r in audit)
        from control_observation import health
        original('final-health-http',health(ex.base));record['status']='PASSED_AWAIT_REVIEW'
    except Exception:record.update(status='FAILED',error=traceback.format_exc())
    finally:
        if installed:
            try:measure('failure-measurement-close','close')
            except Exception:record['measurement_cleanup_error']=traceback.format_exc()
        if active:
            try:command('clean');active=False
            except Exception:record['cleanup_error']=traceback.format_exc()
        try:suite('end-remove-permit','cleanup')
        except Exception:record['permit_cleanup_error']=traceback.format_exc()
        record['active_at_end']=active;save()
        original('SHA256',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()})
    return 0 if record['status']=='PASSED_AWAIT_REVIEW' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for name in ('entry','python','output','mechanism','profile'):p.add_argument('--'+name,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
