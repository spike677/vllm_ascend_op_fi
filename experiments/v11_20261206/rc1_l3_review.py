"""Independent original-file review. Emits a data record, never changes admission."""
import hashlib,json,sys
from pathlib import Path
from acceptance_extract import extract
from rc1_acceptance_review import audit_zero
from queue_policy import target_counts_valid


def require(value,reason):
    if not value:raise ValueError('L3_REVIEW_'+reason)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_bytes())
def response(path):return load(path)['response']


def rows(document,members):
    result=document.get('ranks',[])
    require(document.get('exit_code')==0 and len(result)==len(members) and
            sorted(r.get('rank') for r in result)==sorted(members) and all(r.get('ok') is True for r in result),'RANK_SET')
    return {r['rank']:r for r in result}


def request_proof(path,label,members):
    document=load(path/(label+'.json'));request=document['request'];reply=document['response']
    tokens=reply.get('usage',{}).get('completion_tokens')
    structured=reply.get('status')=='NONFINITE_RESULT'
    if not structured:
        require(type(tokens) is int and 0<tokens<=request['max_tokens'],'ACTUAL_COMPLETION_COUNT')
        choices=reply.get('choices',[])
        require(len(choices)==1 and len(choices[0].get('token_ids',[]))==tokens,'COMPLETION_TOKEN_IDS')
        require(choices[0].get('finish_reason')=='stop' or (choices[0].get('finish_reason')=='length' and tokens==request['max_tokens']),'COMPLETION_FINISH')
    evidence=rows(response(path/(label+'-evidence.json')),members);hashes={};request_ids=set();nonfinite=False
    for rank,row in evidence.items():
        requests=row['value']['requests'];require(len(requests)==1,'SINGLE_REQUEST_EXPECTED')
        rid,steps=next(iter(requests.items()));request_ids.add(rid)
        require(rid.startswith('cmpl-'+request['request_id']+'-'),'ACTUAL_REQUEST_JOIN')
        require((0<len(steps)<=request['max_tokens']) if structured else len(steps)==tokens,'LOGITS_STEP_COUNT')
        if structured:
            fault=reply.get('fault',{});rr={r['rank']:r for r in fault.get('ranks',[])}
            require(fault.get('code')=='INJECTED_NONFINITE_LOGITS' and fault.get('injection_attribution')=='PROVEN' and set(rr)==set(members),'NONFINITE_ATTRIBUTION')
            require(rr[rank]['evidence_sha256']==hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),'NONFINITE_EVIDENCE_SHA')
        require(all(s.get('request_row_join') is True and isinstance(s.get('logits_sha256'),str) and len(s['logits_sha256'])==64 for s in steps),'FULL_LOGITS_REQUIRED')
        hashes[rank]=[s['logits_sha256'] for s in steps]
        nonfinite=nonfinite or any(s.get(k,0)>0 for s in steps for k in ('nan','posinf','neginf'))
    require(len(request_ids)==1,'REQUEST_RANK_JOIN')
    require(all(h==next(iter(hashes.values())) for h in hashes.values()),'LOGITS_RANK_DIVERGED')
    require(nonfinite==(reply.get('status')=='NONFINITE_RESULT'),'NONFINITE_STRUCTURED_ATTRIBUTION')
    return dict(request=request,choices=reply.get('choices',[]),hashes=hashes,nonfinite=nonfinite,ids=request_ids,seconds=document['seconds'])


def equivalent_requests(a,b):
    return {k:v for k,v in a.items() if k!='request_id'}=={k:v for k,v in b.items() if k!='request_id'}


def event_requests(event,fault_ids,kind):
    if event['request_ids']==['@control/enable']:
        require(kind=='weight' and event['frame']==0,'UNEXPECTED_CONTROL_EVENT')
        reads=event.get('request_reads',[])
        if event['counts']['eligible']:
            require(reads and len(reads)==event['reader_calls'],'WEIGHT_READER_COUNT')
            require(all(set(r['request_ids'])<=fault_ids and r['reader'] in event['readers'] and r['frame']>0 for r in reads),'WEIGHT_FOREIGN_REQUEST')
            require(set().union(*(set(r['request_ids']) for r in reads))==fault_ids,'WEIGHT_REQUEST_COVERAGE')
    else:require(set(event['request_ids'])<=fault_ids,'TRACE_FOREIGN_REQUEST')


def review(window,negative_window,candidate,name):
    window=Path(window);negative_window=Path(negative_window);candidate=Path(candidate)
    manifest=load(window/'SHA256SUMS.json')
    for p,h in manifest.items():require(sha(window/p)==h,'ORIGINAL_CHANGED:'+p)
    require(load(window/'window-state.json')['final_cleanup_proven'],'WINDOW_CLEANUP')
    source_sha=sha(candidate/'source-manifest.json');source=load(candidate/'source-manifest.json')
    semantic_module='fault_injection/b3/acceptance_semantics.py'
    semantics_required=semantic_module in source
    plan=load(window/'plan.json');members=plan['members'];installed=load(window/'installed-identity.json')
    require(plan['source_manifest_sha256']==installed['source_manifest_sha256']==source_sha,'SOURCE_IDENTITY')
    for path,h in source.items():
        if not path.endswith('.py') or not path.startswith(('fault_injection/','dcatpfi_tools/','src/')):continue
        module=path.removeprefix('src/').removesuffix('.py').replace('/','.')
        if module.endswith('.__init__'):module=module[:-9]
        require(installed['installed'][module]['sha256']==h,'INSTALLED_FILE:'+module)
    model=installed['model_artifacts']
    require(hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest()==installed['model_artifact_manifest_sha256'],'MODEL_MANIFEST')
    require(any(p.endswith('.safetensors') for p in model),'MODEL_WEIGHTS')
    for p in ('cpu-container.json','no-device.json'):require(load(candidate/p)['status']=='PASSED','FROZEN_CPU')
    dependencies=load(window/'dependency-identity.json');require(dependencies['status']=='PASSED','DEPENDENCIES')
    negative=load(negative_window/'negative-controls.json');negative_identity=load(negative_window/'installed-identity.json')
    require(negative['status']=='PASSED' and negative['source_manifest_sha256']==source_sha,'NEGATIVE_SOURCE')
    require(all(negative_identity[k]==installed[k] for k in ('installed','model_artifacts','software','python','platform')),'NEGATIVE_INSTALLATION_MISMATCH')
    for p,h in negative['originals'].items():require(sha(negative_window/'negative-controls'/p)==h,'NEGATIVE_ORIGINAL_CHANGED')
    require({c['name'] for c in negative['checks']}=={'missing_rank','duplicate_rank','wrong_boot','wrong_mode','extra_recipe_parameter','unknown_name','old_name','extra_cli_parameter','native_wrong_path','native_wrong_sha'},'NEGATIVE_COVERAGE')
    boot=rows(load(window/'bootstrap.json'),members);path=window/plan['output']/name.replace('.','_')
    item=next(i for i in plan['items'] if i['name']==name)
    profile=item.get('profile',plan.get('profile','text'))
    require(profile in ('text','vision','b8','8k','communication'),'PROFILE')
    questions=item.get('questions',plan['questions'])
    shown=rows(response(path/'show.json'),members);cycles=[];owners=set();changed=0
    require(len(questions)==8,'SUITE_SCOPE')
    total_requests=0
    for index in range(2 if profile=='b8' else 8):
        unit=path/(name.replace('.','_')+'-q'+str(index));enabled=response(unit/'inject.json');enabled_rows=rows(enabled,members)
        query=rows(response(unit/'query.json'),members);clean=rows(response(unit/'clean.json'),members)
        require(load(unit/'inject.json')['returncode']==load(unit/'clean.json')['returncode']==0,'CLI_SUCCESS')
        dup=load(unit/'duplicate-inject.json');require(dup['returncode']==dup['response'].get('exit_code')==4 and dup['response'].get('state_unchanged') is True and dup['response'].get('service_healthy') is True,'DUPLICATE_CONTROL')
        pages=sorted((unit/'acceptance-trace').glob('raw-*.json'),key=lambda p:int(p.stem.split('-')[-1]));cursor=iter(pages)
        def rpc(action,payload):
            original=load(next(cursor));require(original['payload']==payload,'TRACE_PAYLOAD');return original['response']
        proof=extract(enabled,members=members,rpc=rpc,save=lambda *args:None)
        require(next(cursor,None) is None,'EXTRA_TRACE_PAGES')
        fault_ids=set();effects=[];batch_sets=[];long_request_proofs=[]
        for tokens in (4,8):
            label=str(tokens) if profile=='b8' else '0-'+str(tokens)
            from rc1_profile_review import request as profile_request,batch_frames,expected_inputs
            options=dict(image_sha256=plan.get('image',{}).get('sha256'),trace_result=proof)
            base=profile_request(unit/'baseline',label,members,profile,**options)
            fault=profile_request(unit/'fault',label,members,profile,**options)
            off=profile_request(unit/'restored',label,members,profile,**options)
            if profile=='8k':long_request_proofs.append(dict(tokens=tokens,baseline=base['long_request_proof'],fault=fault['long_request_proof'],restored=off['long_request_proof']))
            expected_inputs(base['request'],profile,questions,index,item.get('prefix',''))
            require(equivalent_requests(base['request'],fault['request']) and equivalent_requests(base['request'],off['request']),'REQUEST_CHANGED')
            require(base['request']['max_tokens']==tokens and base['request']['seed']==42,'REQUEST_RANGE')
            require(base['choices']==off['choices'] and base['hashes']==off['hashes'] and not base['nonfinite'] and not off['nonfinite'],'RESTORATION')
            effect=fault['nonfinite'] or [c.get('text') for c in base['choices']]!=[c.get('text') for c in fault['choices']]
            changed+=int(effect);fault_ids|=fault['ids'];total_requests+=base['request_count']
            batch_sets.append(list(sorted(fault['ids'])))
            effects.append(dict(tokens=tokens,answer_changed=effect and not fault['nonfinite'],nonfinite=fault['nonfinite'],full_logits_restored=True,requests=base['request_count']))
        batch_proof=batch_frames(unit/'fault',members,enabled_rows,batch_sets) if profile=='b8' else None
        ranks=[]
        for rank in members:
            e=enabled_rows[rank];value=e['value'];internal=value['recipe']['name'];actual=shown[rank]['value'];q=query[rank]['value']
            require(e['contract']['boot_id']==boot[rank]['value']['boot_id'],'BOOT_CHANGED')
            require(value['recipe']==actual['recipe']==boot[rank]['value']['recipes'][internal]['recipe'],'RECIPE_CHANGED')
            targets={t['name'] for t in actual['targets']};sites=proof['review']['ranks'][rank]['sites']
            require(targets and all(any(s==t or s.startswith(t+'/') for s in sites) for t in targets),'TARGET_COVERAGE')
            require({t['name'] for t in q['targets']}==targets and target_counts_valid(q) and not q['failure'],'QUERY_COUNTS')
            require(set(q['requests'])==fault_ids,'REQUEST_CONSUMPTION')
            require(clean[rank]['value'].get('restored') is True,'CLEAN_NOT_PROVEN')
            semantic_checks=[]
            from rc1_semantic_review import check as check_semantics
            for page in proof['pages'][rank]:
                for event in page['events']:
                    event_requests(event,fault_ids,value['recipe']['kind'])
                    semantic=check_semantics(name,event,required=semantics_required)
                    if semantic is not None:semantic_checks.append(dict(sequence=event['sequence'],**semantic))
            owners.add(value['owner']);ranks.append(dict(rank=rank,boot_id=e['contract']['boot_id'],owner=value['owner'],generation=value['generation'],recipe_sha256=value['recipe_sha256'],targets=actual['targets'],trace=proof['review']['ranks'][rank],semantic_checks=semantic_checks))
        require(audit_zero(response(unit/'audit.json'),members),'AUDIT_NOT_ZERO')
        cycles.append(dict(question=index,ranks=ranks,effects=effects,batch_proof=batch_proof,long_request_proofs=long_request_proofs,inject_seconds=load(unit/'inject.json')['seconds'],clean_seconds=load(unit/'clean.json')['seconds']))
    require(len(owners)>=2 and changed>0,'OWNERS_OR_EFFECT')
    return dict(schema='dcat.b3.l3.review.v1',status='REVIEW_PASSED',public_name=name,internal_name=internal,
                source_manifest_sha256=source_sha,model_manifest_sha256=installed['model_artifact_manifest_sha256'],software=installed['software'],
                members=members,profile=profile,mode='acceptance',cycles=cycles,
                changed_request_sets=changed,total_requests=total_requests,qualification_granted=False,
                semantic_reference=dict(required=semantics_required,implementation_sha256=source.get(semantic_module),
                                        device_reference_sha256=source.get('fault_injection/b3/acceptance_reference.py')),
                remaining=['hardware/image/deployment review','reviewer registration decision'],
                originals=dict(window=str(window),manifest_sha256=sha(window/'SHA256SUMS.json'),negative_window=str(negative_window),negative_sha256=sha(negative_window/'negative-controls.json')))


if __name__=='__main__':
    document=review(*sys.argv[1:5]);Path(sys.argv[5]).write_text(json.dumps(document,indent=2)+'\n');print(json.dumps({k:v for k,v in document.items() if k!='cycles'}))
