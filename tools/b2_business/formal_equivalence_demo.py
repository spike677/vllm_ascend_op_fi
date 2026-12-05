"""Use installed dcatpfi-effect; no custom Worker observer or lifecycle shortcut."""
import json,os,subprocess,time,traceback
from pathlib import Path

def run(entry,python,row,output,*,mechanism,profile,**unused):
    from dcatpfi_tools.presentation import read_saved_output
    from dcatpfi_tools.serving_start import HTTPExecutor
    from dcatpfi_tools.service_index import resolve
    from measurement_equivalence import compare_measurement
    output=Path(output);output.mkdir(exist_ok=False);source=Path(__file__).parent
    expected=json.loads((source/'measurement-expected.json').read_bytes())[mechanism]
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
    env['PATH']=str(Path(entry).parent)+os.pathsep+str(Path(python).parent)+os.pathsep+env.get('PATH','')
    report=dict(status='RUNNING',mechanism=mechanism,profile=profile,commands=[],permit_installed=False,active_at_end=False)
    ex=HTTPExecutor('http://127.0.0.1:18947');active=False
    def save(name,value):(output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    def command(label,args,expected_code=0):
        started=time.monotonic();p=subprocess.run([str(a) for a in args],env=env,capture_output=True,timeout=1800)
        (output/(label+'.stdout')).write_bytes(p.stdout);(output/(label+'.stderr')).write_bytes(p.stderr)
        report['commands'].append(dict(label=label,exit_code=p.returncode,seconds=time.monotonic()-started));save('run.json',report)
        if p.returncode!=expected_code:raise ValueError('FORMAL_COMMAND_FAILED:'+label+':'+str(p.returncode))
        return p.stdout.decode()
    def dcat(verb,label=None,code=0):
        label=label or verb;value=read_saved_output(command(label,[entry,verb+' '+mechanism],code));save(label+'.json',value);return value
    def effect(action,label):
        path=output/('measurement-'+action+'.json')
        command(label,[python,'-m','dcatpfi_effect.cli',action,mechanism,'--suite','validation4','--output',path])
        value=json.loads(path.read_bytes())
        if value['exit_code']!=0:raise ValueError('PACKAGED_MEASUREMENT_REFUSED:'+str(value))
        return value['result']
    def audit(label):
        socket=resolve(mechanism,endpoint='control_status')['socket']
        raw=command(label,['curl','--silent','--show-error','--fail','--unix-socket',socket,'http://localhost/audit'])
        value=json.loads(raw);save(label+'.json',value)
        if sorted(r['rank'] for r in value['ranks'])!=[0,1] or any(r.get(k)!=0 for r in value['ranks'] for k in ('leases','owners','bindings','wrappers')):raise ValueError('MEASUREMENT_WRAPPERS_NOT_RELEASED')
        return value
    save('request.json',dict(temperature=0,seed=42,max_tokens=4,logprobs=None,suite='validation4'))
    try:
        dcat('show');effect('baseline','baseline');audit('pre-inject-audit')
        dcat('inject');active=True
        if mechanism=='external.row14_int8_token_post':
            refused=dcat('inject','repeat-inject',4)
            if refused.get('scheduler_paused') or refused.get('pause_uncertain') or refused.get('state_unchanged') is not True or refused.get('service_healthy') is not True:raise ValueError('REPEAT_INJECT_SERVICE_NOT_PROVEN')
            t=time.monotonic();reply=ex.post('/v1/completions',dict(model='acceptance',prompt='What is 2 + 2? Reply with only the number.',temperature=0,seed=42,max_tokens=4))
            save('post-refusal-request.json',reply)
            if not reply.get('choices'):raise ValueError('POST_REFUSAL_REQUEST_NOT_COMPLETED')
            paused=ex.get('/is_paused');save('post-refusal-scheduler.json',paused)
            if paused.get('is_paused') is not False:raise ValueError('POST_REFUSAL_SCHEDULER_PAUSED')
            report['refusal_then_request']=dict(exit_code=4,request_completed=True,seconds=time.monotonic()-t,scheduler_resumed=True)
        effect('measure','fault');dcat('query');dcat('clean');active=False
        measured=effect('report','health');audit('post-measurement-audit')
        proof=compare_measurement(measured['record'],expected['record']);save('equivalence.json',proof)
        report.update(status='PASSED_AWAIT_ORIGINAL_REVIEW',health_text_exact=True,audit_zero=True,equivalence=proof,source=expected['source'],measurement_backend='INSTALLED_DCATPFI_EFFECT')
    except BaseException:report.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        if active:
            try:dcat('clean','failure-clean');active=False
            except Exception:report['cleanup_error']=traceback.format_exc()
        report['active_at_end']=active;save('run.json',report)
    return report
