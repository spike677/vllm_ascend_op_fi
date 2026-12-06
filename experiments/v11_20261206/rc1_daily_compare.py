"""Exact c22/c23 daily behavior comparison from sealed raw originals."""
import json
from pathlib import Path
from rc1_l3_review import load,sha,response,rows,equivalent_requests
from rc1_profile_review import request,expected_inputs
from rc1_acceptance_review import audit_zero
from queue_policy import target_counts_valid


def need(ok,reason):
    if not ok:raise ValueError('DAILY_COMPARE_'+reason)


def pair(left,right):
    need(equivalent_requests(left['request'],right['request']),'REQUEST_CHANGED')
    need(left['choices']==right['choices'],'ANSWER_CHANGED')
    need(left['hashes']==right['hashes'],'FULL_LOGITS_BYTES_CHANGED')
    need(left['nonfinite']==right['nonfinite'],'NONFINITE_CHANGED')


def context(window,expected_sha):
    w=Path(window);plan=load(w/'plan.json');installed=load(w/'installed-identity.json')
    need(plan.get('mode')=='daily','MODE')
    need(plan['source_manifest_sha256']==installed['source_manifest_sha256']==expected_sha,'SOURCE_IDENTITY')
    s=load(w/'window-state.json')
    need(s.get('final_cleanup_proven') is True and s.get('isolation_removed') is True,'WINDOW_RECOVERY')
    manifest=load(w/'SHA256SUMS.json')
    for name,digest in manifest.items():need(sha(w/name)==digest,'ORIGINAL_CHANGED:'+name)
    need(load(w/'dependency-identity.json')['status']=='PASSED','DEPENDENCIES')
    return w,plan,installed


def deployment(window):
    w=Path(window);args=load(w/'launch.json');out=[];i=0
    while i<len(args):
        value=args[i]
        if value=='--name':out.extend([value,'<window-container>']);i+=2;continue
        if value in ('-v','--volume'):
            source,sep,target=args[i+1].partition(':')
            if target in ('/candidate:ro','/evidence:rw'):source='<'+target.split(':')[0]+'>'
            out.extend([value,source+sep+target]);i+=2;continue
        out.append(value);i+=1
    return dict(arguments=out,launch_sha256=sha(w/'launch.sh'))


def review(left,right,left_sha,right_sha,name):
    a,ap,ai=context(left,left_sha);b,bp,bi=context(right,right_sha)
    for key in ('model_artifact_manifest_sha256','model_artifacts','software','python','platform'):
        need(ai[key]==bi[key],'ENVIRONMENT_CHANGED:'+key)
    need(load(a/'dependency-identity.json')==load(b/'dependency-identity.json'),'DEPENDENCIES_CHANGED')
    need(deployment(a)==deployment(b),'DEPLOYMENT_CHANGED')
    members=ap['members'];need(members==bp['members'],'GROUP_CHANGED')
    x=next(i for i in ap['items'] if i['name']==name);y=next(i for i in bp['items'] if i['name']==name)
    need(x==y,'ITEM_CONFIGURATION_CHANGED')
    profile=x.get('profile',ap.get('profile','text'));need(profile==y.get('profile',bp.get('profile','text')),'PROFILE_CHANGED')
    questions=x.get('questions',ap['questions']);need(len(questions)==8 and questions==y.get('questions',bp['questions']),'QUESTION_SCOPE')
    need(ap.get('image')==bp.get('image'),'IMAGE_CHANGED')
    paths=[a/ap['output']/name.replace('.','_'),b/bp['output']/name.replace('.','_')]
    stages=[]
    for p in paths:
        need(load(p/'review.json')['status']=='PASSED','DAILY_ITEM_FAILED')
        enabled=rows(response(p/'inject.json'),members);status=rows(response(p/'query.json'),members);clean=rows(response(p/'clean.json'),members)
        need(load(p/'inject.json')['returncode']==load(p/'clean.json')['returncode']==0,'CLI_FAILED')
        need(audit_zero(response(p/'audit.json'),members),'AUDIT_NOT_ZERO')
        for rank in members:
            need(target_counts_valid(status[rank]['value']) and not status[rank]['value'].get('failure'),'COUNTS_FAILED')
            need(clean[rank]['value'].get('restored') is True,'CLEAN_NOT_PROVEN')
        labels=[str(t) for t in (4,8)] if profile=='b8' else [f'{i}-{t}' for i in range(8) for t in (4,8)]
        proof={}
        for stage in ('baseline','fault','restored'):
            proof[stage]={}
            for label in labels:
                value=request(p/stage,label,members,profile,image_sha256=ap.get('image',{}).get('sha256'))
                expected_inputs(value['request'],profile,questions,0 if profile=='b8' else int(label.split('-')[0]),x.get('prefix',''))
                need(value['request']['max_tokens']==int(label.split('-')[-1]),'GENERATION_LENGTH')
                proof[stage][label]=value
        for label in labels:
            pair(proof['baseline'][label],proof['restored'][label])
            need(not proof['baseline'][label]['nonfinite'],'BASELINE_NONFINITE')
        stages.append(proof)
    for stage in stages[0]:
        for label in stages[0][stage]:pair(stages[0][stage][label],stages[1][stage][label])
    return dict(status='BITWISE_DAILY_EQUIVALENCE_PASSED',name=name,profile=profile,
                c22_source_manifest_sha256=left_sha,c23_source_manifest_sha256=right_sha,
                full_logits_compared=True,normalization_used=False,qualification_granted=False,
                requests_per_stage=sum(v['request_count'] for v in stages[0]['baseline'].values()),
                originals={str(w):sha(w/'SHA256SUMS.json') for w in (a,b)})


if __name__=='__main__':
    import sys
    result=review(*sys.argv[1:6]);Path(sys.argv[6]).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
