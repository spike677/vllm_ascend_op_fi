"""One formal dcat cycle plus exact prior-workload tensor comparison in that service."""
import hashlib,json,os,subprocess,time,traceback,uuid
from pathlib import Path


def run(entry,python,row,output,*,mechanism,profile,**unused):
    from dcatpfi_tools.serving_start import HTTPExecutor
    from dcatpfi_tools.presentation import read_saved_output
    from phase_equivalence import compare
    source=Path(__file__).parent;output=Path(output);output.mkdir(exist_ok=False)
    expected=json.loads((source/'equivalence-expected.json').read_bytes())[mechanism]
    questions=expected['questions'];sampling=expected['sampling']
    if sampling['temperature']!=0 or sampling['seed']!=42:raise ValueError('EXACT_SAMPLING_REQUIRED')
    ex=HTTPExecutor('http://127.0.0.1:18947')
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
    env['PATH']=str(Path(entry).parent)+os.pathsep+str(Path(python).parent)+os.pathsep+env.get('PATH','')
    report=dict(status='RUNNING',mechanism=mechanism,profile=profile,commands=[],permit_installed=False,active_at_end=False)
    installed=False;active=False
    def save(name,value):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    def command(verb):
        start=time.monotonic();p=subprocess.run([entry,verb+' '+mechanism],env=env,capture_output=True,timeout=1800)
        (output/(verb+'.stdout')).write_bytes(p.stdout);(output/(verb+'.stderr')).write_bytes(p.stderr)
        report['commands'].append(dict(label=verb,exit_code=p.returncode,seconds=time.monotonic()-start));save('run.json',report)
        if p.returncode:raise ValueError('FORMAL_COMMAND_FAILED:'+verb+':'+str(p.returncode))
        value=read_saved_output(p.stdout.decode());save(verb+'.json',value)
        if value.get('exit_code',0):raise ValueError('FORMAL_COMMAND_BODY_REFUSED:'+verb)
        return value
    def observe(action,**options):
        rows=ex.collective_rpc('formal_observe',args=(action,options))
        if sorted(r.get('rank',-1) for r in rows)!=[0,1] or any(r.get('status')=='REFUSED' for r in rows):
            raise ValueError('FORMAL_OBSERVATION_RANKS_OR_REFUSAL')
        return rows
    prompts=[q['prompt'] for q in questions['questions']]
    save('request.json',dict(model='acceptance',prompt=prompts,**sampling))
    def inference(phase):
        start=time.monotonic();observe('effect_raw_begin',phase=phase,teacher_forcing=False)
        try:
            if profile=='vision_deterministic_64_tokens4':
                from tools.effect_visual_runner import fixture_images
                from formal_workload import visual_effect_reply
                images,ids=fixture_images();reply=visual_effect_reply(ex,prompts,sampling,images,ids)
            elif profile=='text_1024_batch8_tokens4':
                from formal_workload import effect_payload
                reply=ex.post('/v1/completions',dict(effect_payload(prompts,sampling),return_token_ids=True))
            else:
                choices=[]
                for index,prompt in enumerate(prompts):
                    response=ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,
                        min_tokens=sampling['max_tokens'],ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,**sampling))
                    save(phase+'-request-'+str(index)+'.json',response)
                    if len(response['choices'])!=1:raise ValueError('SERIAL_REQUEST_ID_JOIN')
                    choices.append(dict(response['choices'][0],index=index))
                reply=dict(choices=choices)
        finally:
            rows=observe('effect_raw_end');save(phase+'-observation.json',rows)
        save(phase+'.response.json',reply)
        report['commands'].append(dict(label=phase,exit_code=0,seconds=time.monotonic()-start));save('run.json',report)
        reference='fault' if phase=='fault' else 'baseline'
        report.setdefault('equivalence',{})[phase]=compare(rows,expected['phases'][reference]);save('run.json',report)
        return [c.get('text',c.get('message',{}).get('content')) for c in sorted(reply['choices'],key=lambda c:c['index'])]
    try:
        command('show')
        observe('effect_raw_install',owner='formal-equivalence-'+uuid.uuid4().hex,request_hidden=mechanism=='quant.batch_shared_scale');installed=True
        baseline=inference('baseline')
        command('inject');active=True
        inference('fault');command('query');command('clean');active=False
        health=inference('health')
        if baseline!=health:raise ValueError('FORMAL_RESPONSE_NOT_RESTORED')
        report.update(status='PASSED_AWAIT_ORIGINAL_REVIEW',health_text_exact=True,audit_zero=False,source=expected['source'])
    except BaseException:
        report.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        if active:
            try:command('clean');active=False
            except Exception:report['cleanup_error']=traceback.format_exc()
        if installed:
            try:save('observer-close.json',observe('effect_raw_close'))
            except Exception:report.update(status='FAILED',observer_cleanup_error=traceback.format_exc())
        report['active_at_end']=active;save('run.json',report)
    return report
