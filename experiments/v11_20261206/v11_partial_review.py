"""Review healthy development items while preserving a proven item-local failure.

This is not the full-pass reviewer and cannot grant qualification. It supports
only the already diagnosed visual QMM view rejection; unknown failures stop it.
"""
from rc1_l3_review import load,sha,rows,response
from rc1_profile_review import request,expected_inputs
from rc1_acceptance_review import audit_zero
from v11_regression_review import identity_context,daily_item,check_requests,need
from v11_injection_window import SOURCE

NAME='matmul.accumulation_range'


def partition(plan,queue):
    names={i['name'] for i in plan['items']}
    need(len(names)==len(plan['items']) and set(queue['items'])==names,'PARTIAL_ALL_ITEMS_ATTEMPTED')
    failed={n for n,v in queue['items'].items() if v.get('status')!='COMPLETE'}
    need(failed=={NAME} and queue['items'][NAME]['status']=='PAUSED','PARTIAL_KNOWN_FAILURE_ONLY')
    return names-failed,failed


def visual_target_failure(shown,query,clean,members):
    expected_bad={f'visual.blocks.{i}.{suffix}' for i in range(27) for suffix in ('attn.qkv','mlp.linear_fc1')}
    proofs=[]
    for rank in members:
        q=query[rank]['value'];targets=q['targets'];names={t['name'] for t in targets}
        need(query[rank].get('ok') is True and q.get('failure')=='B3_REAL_QMM_PAIR_UNPROVEN','PARTIAL_FAILURE_REASON')
        need(len(targets)==len(names)==231 and names=={t['name'] for t in shown[rank]['value']['targets']},'PARTIAL_TARGET_SET')
        bad=[t for t in targets if t['failed']]
        need({t['name'] for t in bad}==expected_bad and all(t['applied']==t['consumed']==0 for t in bad),'PARTIAL_REFUSED_TARGETS')
        good=[t for t in targets if not t['failed']]
        need(len(good)==177 and all(t['applied']==t['consumed'] and t['applied']>0 for t in good),'PARTIAL_OTHER_TARGETS')
        need(clean[rank].get('ok') is True and clean[rank]['value'].get('restored') is True,'PARTIAL_CLEAN')
        proofs.append(dict(rank=rank,targets=231,refused_targets=54,healthy_targets=177,
                           applied=sum(t['applied'] for t in good),consumed=sum(t['consumed'] for t in good)))
    return proofs


def known_failure(window,plan,item):
    need(item['name']==NAME and item['profile']=='vision','PARTIAL_VISUAL_PROFILE')
    members=plan['members'];p=window/plan['output']/NAME.replace('.','_')
    need(load(p/'review.json')['status']=='FAILED','PARTIAL_FAILED_ORIGINAL')
    shown,enabled,query,clean=[rows(response(p/n),members) for n in ('show.json','inject.json','query.json','clean.json')]
    need(load(p/'inject.json')['returncode']==load(p/'clean.json')['returncode']==0,'PARTIAL_CONTROL_COMMAND')
    proofs=visual_target_failure(shown,query,clean,members)
    need(audit_zero(response(p/'audit.json'),members),'PARTIAL_AUDIT')
    fault_ids=set();restored=0
    for i in range(8):
        for count in (4,8):
            label=f'{i}-{count}'
            base,fault,off=[request(p/stage,label,members,'vision',image_sha256=plan['image']['sha256']) for stage in ('baseline','fault','restored')]
            expected_inputs(base['request'],'vision',item['questions'],i,item.get('prefix',''))
            need(base['request']['max_tokens']==count and base['request']['temperature']==0 and base['request']['seed']==42,'PARTIAL_REQUEST_PARAMETERS')
            check_requests(base,fault,off);fault_ids|=fault['ids'];restored+=1
    for rank in members:
        need(set(query[rank]['value']['requests'])==fault_ids,'PARTIAL_REQUEST_JOIN')
        need(shown[rank]['value']['recipe']==enabled[rank]['value']['recipe']==query[rank]['value']['recipe'],'PARTIAL_RECIPE')
    failures=[]
    for f in sorted(window.glob('executor-*-failed.json')):
        raw=load(f);index=f.name.removeprefix('executor-').removesuffix('-failed.json')
        need(index.isdigit() and raw['item']==NAME and raw['active'] is False,'PARTIAL_FAILURE_STATE')
        need(audit_zero(load(window/f'pause-{index}-audit.json'),members),'PARTIAL_PAUSE_AUDIT')
        failures.append(dict(path=f.name,sha256=sha(f),pause_audit_sha256=sha(window/f'pause-{index}-audit.json')))
    need(len(failures)==1,'PARTIAL_NO_AUTOMATIC_RETRY')
    return dict(name=NAME,status='FAILED_CLEANED_OWNER_DECISION_REQUIRED',reason='B3_REAL_QMM_PAIR_UNPROVEN',
                ranks=proofs,restored_request_sets=restored,failures=failures,qualification_granted=False)


def review(window,candidate):
    window,plan,config,boot=identity_context(window,candidate)
    need(config['profile']=='qwen' and plan['mode']=='daily','PARTIAL_DEVELOPMENT_DAILY_ONLY')
    passed,failed=partition(plan,load(window/plan['output']/'queue-state.json'))
    blocked=known_failure(window,plan,next(i for i in plan['items'] if i['name']==NAME))
    records=[daily_item(window,plan,boot,i) for i in plan['items'] if i['name'] in passed]
    return dict(status='V11_DEVELOPMENT_PARTIAL_REVIEW_FAILED_ITEM_PRESERVED',source_manifest_sha256=SOURCE,
                window=str(window),original_manifest_sha256=sha(window/'SHA256SUMS.json'),records=records,
                passed=len(records),failed_names=sorted(failed),failed_records=[blocked],
                qualification_granted=False,all_items_passed=False,independent_work_may_continue=True)
