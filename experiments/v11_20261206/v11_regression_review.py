"""Review V01-V04 originals without granting a new model's qualification."""
import hashlib,json,pathlib
from rc1_l3_review import load,sha,rows,response,equivalent_requests,request_proof,event_requests
from rc1_profile_review import request,expected_inputs,batch_frames
from rc1_acceptance_review import audit_zero
from queue_policy import target_counts_valid
from acceptance_extract import extract
from v11_injection_window import SOURCE,INITIAL,compare,validate_candidate,validate_prerequisite

def need(ok,reason):
    if not ok:raise ValueError('V11_REGRESSION_REVIEW_'+reason)

def check_requests(base,fault,off):
    need(equivalent_requests(base['request'],fault['request']) and equivalent_requests(base['request'],off['request']),'REQUEST_CHANGED')
    need(base['choices']==off['choices'] and base['hashes']==off['hashes'] and not base['nonfinite'] and not off['nonfinite'],'RESTORATION')
    return fault['nonfinite'] or [c.get('text') for c in base['choices']]!=[c.get('text') for c in fault['choices']]

def check_daily_parameters(item,request,count):
    # Sampling-noise bias requires the predeclared stochastic sampler route.
    # All other reviewed daily items retain the deterministic temperature 0.
    sampling=item['name']=='sampling.noise_bias'
    need((item['internal_name']=='b3.row24.sampling_noise_bias')==sampling,'SAMPLING_IDENTITY')
    expected_temperature=1.0 if sampling else 0
    need(item.get('temperature',0)==expected_temperature,'PLANNED_TEMPERATURE')
    need(request['max_tokens']==count and request['temperature']==expected_temperature and request['seed']==42,'PARAMETERS')

def identity_context(window,candidate):
    window=pathlib.Path(window);candidate=pathlib.Path(candidate);validate_candidate(candidate)
    state=load(window/'window-state.json')
    need(state['phase']=='WINDOW_CLOSED' and state.get('final_cleanup_proven') is True and state.get('isolation_removed') is True and not state.get('error'),'CLOSED_CLEAN')
    manifest=load(window/'SHA256SUMS.json')
    for n,h in manifest.items():
        p=(window/n).resolve();need(p.is_relative_to(window.resolve()) and sha(p)==h,'ORIGINAL:'+n)
    plan=load(window/'plan.json');config=load(window/'window-config.json');installed=load(window/'installed-identity.json')
    need(plan['source_manifest_sha256']==installed['source_manifest_sha256']==state['source_manifest_sha256']==SOURCE,'SOURCE')
    need(plan['members']==[0,1],'GROUP')
    for n,h in load(candidate/'source-manifest.json').items():
        if not n.endswith('.py') or not n.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
        module=n.removeprefix('src/').removesuffix('.py').replace('/','.').removesuffix('.__init__')
        value=installed['installed'][module];need(value['sha256']==h and '/site-packages/' in value['path'],'INSTALLED:'+module)
    model=installed['model_artifacts'];need(hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest()==installed['model_artifact_manifest_sha256'],'MODEL')
    survey_root=validate_prerequisite(window,config)
    survey=load(survey_root/'survey.json');previous=load(survey_root/'installed-identity.json')
    need(previous['model_artifact_manifest_sha256']==installed['model_artifact_manifest_sha256'],'SURVEY_MODEL_DRIFT')
    boot=load(window/'bootstrap.json');proof=compare(boot,survey,[i['internal_name'] for i in plan['items']],config['profile'])
    need(load(window/'survey-bootstrap-comparison.json')['status']==proof['status'],'BOOTSTRAP_PROOF')
    from rc1_registration_review import environment
    environment(load(window/'actual-environment.json'),installed,load(window/'launch.json'),SOURCE)
    need(load(window/'dependency-identity.json')['status']=='PASSED','DEPENDENCIES')
    return window,plan,config,boot


def common(window,candidate):
    window,plan,config,boot=identity_context(window,candidate)
    queue=load(window/plan['output']/'queue-state.json');names={i['name'] for i in plan['items']}
    need(set(queue['items'])==names and all(r['status']=='COMPLETE' for r in queue['items'].values()),'INCOMPLETE')
    return window,plan,config,boot

def daily_item(window,plan,boot,item):
    p=window/plan['output']/item['name'].replace('.','_');members=plan['members'];profile=item['profile']
    need(load(p/'review.json')['status']=='PASSED','ITEM_FAILED')
    shown=rows(response(p/'show.json'),members);enabled=rows(response(p/'inject.json'),members)
    query=rows(response(p/'query.json'),members);clean=rows(response(p/'clean.json'),members)
    need(load(p/'inject.json')['returncode']==load(p/'clean.json')['returncode']==0,'CLI')
    need(audit_zero(response(p/'audit.json'),members),'AUDIT')
    for rank in members:
        q=query[rank]['value'];actual=shown[rank]['value'];e=enabled[rank]['value']
        original=next(r for r in boot['ranks'] if r['rank']==rank)['value']['recipes'][item['internal_name']]
        need(q['recipe']==actual['recipe']==e['recipe']==original['recipe'],'RECIPE')
        need(target_counts_valid(q) and not q['failure'],'COUNTS')
        need({t['name'] for t in actual['targets']}=={t['name'] for t in q['targets']},'TARGETS')
        need(clean[rank]['value']['restored'] is True,'CLEAN')
    labels=[str(t) for t in (4,8)] if profile=='b8' else [f'{i}-{t}' for i in range(8) for t in (4,8)]
    effects=[];fault_ids=set();batch_sets=[]
    for label in labels:
        values=[request(p/stage,label,members,profile,image_sha256=plan.get('image',{}).get('sha256')) for stage in ('baseline','fault','restored')]
        base,fault,off=values;expected_inputs(base['request'],profile,item['questions'],0 if profile=='b8' else int(label.split('-')[0]),item.get('prefix',''))
        check_daily_parameters(item,base['request'],int(label.split('-')[-1]))
        effects.append(check_requests(base,fault,off));fault_ids|=fault['ids'];batch_sets.append(sorted(fault['ids']))
    need(any(effects),'NO_EFFECT')
    for rank in members:need(set(query[rank]['value']['requests'])==fault_ids,'CONSUMER_REQUEST_JOIN')
    b=batch_frames(p/'fault',members,enabled,batch_sets) if profile=='b8' else None
    return dict(name=item['name'],status='DEVELOPMENT_DAILY_PASSED',profile=profile,effect_request_sets=sum(effects),
                exact_restoration=True,rank_count=2,batch_proof=b,qualification_granted=False,
                actual_targets={str(rank):shown[rank]['value']['targets'] for rank in members},
                counts={str(rank):query[rank]['value']['targets'] for rank in members})

def v2_item(window,plan,boot,item):
    from v11_v2_executor import prompt,TOKENIZER_SHA
    need(item['internal_name'] in INITIAL and plan['tokenizer_config_sha256']==TOKENIZER_SHA,'V2_SCOPE')
    p=window/plan['output']/item['name'].replace('.','_');members=plan['members'];shown=rows(response(p/'show.json'),members)
    need(len(plan['questions'])==8,'QUESTION_COUNT');cycles=[];owners=set();effects=0
    for index,question in enumerate(plan['questions']):
        unit=p/(item['name'].replace('.','_')+'-q'+str(index));enabled=response(unit/'inject.json');e=rows(enabled,members)
        query=rows(response(unit/'query.json'),members);clean=rows(response(unit/'clean.json'),members)
        need(load(unit/'inject.json')['returncode']==load(unit/'clean.json')['returncode']==0,'CLI')
        duplicate=load(unit/'duplicate-inject.json');need(duplicate['returncode']==duplicate['response']['exit_code']==4 and duplicate['response']['state_unchanged'] and duplicate['response']['service_healthy'],'DUPLICATE_CONTROL')
        pages=iter(sorted((unit/'acceptance-trace').glob('raw-*.json'),key=lambda p:int(p.stem.split('-')[-1])))
        def rpc(action,payload):
            r=load(next(pages));need(r['payload']==payload,'TRACE_PAYLOAD');return r['response']
        trace=extract(enabled,members=members,rpc=rpc,save=lambda *args:None);need(next(pages,None) is None,'TRACE_EXTRA')
        ids=set();current_effects=[]
        for count in (4,8):
            base,fault,off=[request_proof(unit/stage,'0-'+str(count),members) for stage in ('baseline','fault','restored')]
            need(base['request']['prompt']==prompt(item.get('prefix','')+question),'V2_TEMPLATE')
            need(base['request']['max_tokens']==count and base['request']['temperature']==0 and base['request']['seed']==42,'PARAMETERS')
            current_effects.append(check_requests(base,fault,off));ids|=fault['ids']
        for rank in members:
            v=e[rank]['value'];q=query[rank]['value'];actual=shown[rank]['value'];owners.add(v['owner'])
            original=next(r for r in boot['ranks'] if r['rank']==rank)['value']['recipes'][item['internal_name']]
            need(v['recipe']==q['recipe']==actual['recipe']==original['recipe'],'RECIPE')
            need(target_counts_valid(q) and not q['failure'] and set(q['requests'])==ids,'CONSUMERS')
            targets={t['name'] for t in actual['targets']};sites=trace['review']['ranks'][rank]['sites']
            need(targets and all(any(s==t or s.startswith(t+'/') for s in sites) for t in targets),'TRACE_TARGET_COVERAGE')
            for page in trace['pages'][rank]:
                for event in page['events']:event_requests(event,ids,v['recipe']['kind'])
            need(clean[rank]['value']['restored'] is True,'CLEAN')
        need(audit_zero(response(unit/'audit.json'),members),'AUDIT');effects+=sum(current_effects)
        cycles.append(dict(question=index,effects=current_effects,trace=trace['review'],exact_restoration=True))
    need(len(owners)>=2 and effects>0,'OWNERS_OR_EFFECT')
    return dict(name=item['name'],status='V2_DEVELOPMENT_EVIDENCE_PASSED',owners=len(owners),cycles=cycles,effect_request_sets=effects,qualification_granted=False)

def review(window,candidate):
    window,plan,config,boot=common(window,candidate)
    rows_=[(daily_item if config['profile']=='qwen' else v2_item)(window,plan,boot,i) for i in plan['items']]
    return dict(status='V11_DEVELOPMENT_WINDOW_REVIEW_PASSED',profile=config['profile'],source_manifest_sha256=SOURCE,
                window=str(window),original_manifest_sha256=sha(window/'SHA256SUMS.json'),records=rows_,qualification_granted=False)

if __name__=='__main__':
    import sys
    v=review(*sys.argv[1:3]);pathlib.Path(sys.argv[3]).write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(dict(status=v['status'],items=len(v['records']),qualification_granted=False)))
