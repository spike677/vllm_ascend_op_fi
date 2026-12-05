"""Host-side demonstration through installed dcat; no per-mechanism environment."""
import argparse,base64,datetime,hashlib,json,os,subprocess,time,traceback
from pathlib import Path

def run(entry,python,row,output,*,mechanism=None,profile=None,measure=True,ready=None):
    entry,python,output=map(Path,(entry,python,output));output.mkdir(parents=True,exist_ok=False)
    from dcatpfi_tools.service_index import resolve
    if mechanism is None:
        plan=json.loads((Path(__file__).with_name('typical-rows.json')).read_bytes())
        item=next(r for r in plan['rows'] if r['row']==row and r.get('mechanism'))
        mechanism,profile=item['mechanism'],item['profile']
    from business_endpoint import endpoint
    if ready is None:ready=output.parent/'service/ready.json'
    business=endpoint(ready,mechanism,resolve);sock=business['audit']
    env={k:v for k,v in os.environ.items() if not k.startswith(('DCAT','DEMONCAT')) and k!='PYTHONPATH'}
    env['PATH']=str(entry.parent)+os.pathsep+str(python.parent)+os.pathsep+env.get('PATH','')
    report=dict(status='RUNNING',row=row,mechanism=mechanism,profile=profile,commands=[],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    active=False
    def save():(output/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    def command(label,args,*,expected=0,timeout=1800):
        start=time.monotonic();p=subprocess.run([str(a) for a in args],env=env,capture_output=True,timeout=timeout)
        (output/(label+'.stdout')).write_bytes(p.stdout);(output/(label+'.stderr')).write_bytes(p.stderr)
        report['commands'].append(dict(label=label,args=[str(a) for a in args],exit_code=p.returncode,seconds=time.monotonic()-start,
             stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest()));save()
        print(label+': '+p.stdout.decode(errors='replace'),flush=True)
        if p.returncode!=expected:raise ValueError('COMMAND_FAILED:'+label+':'+str(p.returncode)+':'+p.stderr.decode(errors='replace')[-1000:])
        return p.stdout
    def dcat(verb):
        raw=command(verb,[entry,verb+' '+mechanism])
        from dcatpfi_tools.presentation import read_saved_output
        result=read_saved_output(raw.decode('utf8'))
        (output/(verb+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        if result.get('exit_code',0)!=0:raise ValueError('SAVED_OPERATION_FAILED:'+verb)
        if verb=='query':
            all_raw=command('query-all',[entry,'query fault'])
            aggregate=read_saved_output(all_raw.decode('utf8'))
            (output/'query-all.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2)+'\n')
            assert any(s['mechanism']==mechanism and s['state']=='ACTIVE' for s in aggregate['sessions'])
        return raw
    prompt='Sort 3, 1, 2 in ascending order. Reply with only the numbers.'
    sampling=dict(temperature=0,seed=42,max_tokens=32 if row in (7,14,30) else 4)
    if profile=='vision_deterministic_64_tokens4':prompt='Describe the image briefly.'
    if profile=='text_1024_tokens16':sampling['max_tokens']=16;measure=False
    if profile=='text_1024_batch8_tokens4':
        from dcatpfi_effect.questions import manifest
        prompt=[q['prompt'] for q in manifest('extension8')['questions']];measure=False
    if profile=='text_8192_tokens4':
        prompt=json.loads(Path(__file__).with_name('long-prompt.json').read_bytes());measure=False
    if mechanism=='external.row24_exponential_noise':sampling['temperature']=.8;measure=False
    payload=dict(model='acceptance',prompt=prompt,**sampling)
    request_url=business['url']
    if profile=='vision_deterministic_64_tokens4' and business['transport']=='DIRECT_VLLM_HTTP':
        image=Path(__file__).with_name('image.png').read_bytes()
        payload=dict(model='acceptance',messages=[dict(role='user',content=[dict(type='text',text=prompt),
            dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(image).decode()))])],**sampling)
        request_url=request_url.removesuffix('/v1/completions')+'/v1/chat/completions'
    (output/'request.json').write_text(json.dumps(payload)+'\n')
    def inference(phase):
        args=['curl','--silent','--show-error',*business['curl'],'--output',str(output/(phase+'.response.json')),
            '--write-out','%{http_code}','-H','Content-Type: application/json','-H','Accept: application/json',
            '--data-binary','@'+str(output/'request.json'),request_url]
        code=command(phase,args).decode().strip()
        if code!='200':raise ValueError('DEMO_HTTP_FAILED:'+phase+':'+code+':'+(output/(phase+'.response.json')).read_text()[:1000])
        body=json.loads((output/(phase+'.response.json')).read_bytes())
        (output/(phase+'.txt')).write_text('\n'.join(c.get('text',c.get('message',{}).get('content','')) for c in sorted(body['choices'],key=lambda c:c['index'])))
        print(json.dumps(body,ensure_ascii=False),flush=True)
    def effect(action):
        return command('measurement-'+action,[python,'-m','dcatpfi_effect.cli',action,mechanism,'--output',output/('measurement-'+action+'.json')])
    save()
    try:
        dcat('show');inference('baseline')
        if measure:effect('baseline')
        dcat('inject');active=True
        inference('fault');command('npu-smi',['npu-smi','info'])
        if measure:effect('measure')
        dcat('query');dcat('clean');active=False
        inference('health')
        if measure:effect('report')
        raw=command('audit',['curl','--silent','--show-error','--fail','--unix-socket',sock,'http://localhost/audit'])
        audit=json.loads(raw);(output/'audit.json').write_bytes(raw)
        assert sorted(r['rank'] for r in audit['ranks'])==[0,1]
        assert all(r[k]==0 for r in audit['ranks'] for k in ('leases','owners','bindings','wrappers'))
        assert not any(r['permit_present'] for r in audit['formal'])
        assert (output/'baseline.txt').read_bytes()==(output/'health.txt').read_bytes(),'DEMO_TEXT_RESTORE_MISMATCH'
        report.update(status='PASSED_AWAIT_ORIGINAL_REVIEW',audit_zero=True,health_text_exact=True,
                      answer_changed=(output/'baseline.txt').read_bytes()!=(output/'fault.txt').read_bytes(),measurement=measure)
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc())
        if active:
            try:command('failure-clean',[entry,'clean '+mechanism]);active=False
            except Exception as error:report['cleanup_error']=repr(error)
        raise
    finally:
        report['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();report['active_at_end']=active;save()
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int);p.add_argument('--output',required=True)
    p.add_argument('--entry',required=True);p.add_argument('--python',required=True)
    p.add_argument('--ready');p.add_argument('--mechanism');p.add_argument('--profile');p.add_argument('--no-measure',action='store_true')
    args=vars(p.parse_args());args['measure']=not args.pop('no_measure');run(**args)
