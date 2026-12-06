"""Review the preserved text/vision profile failure; never qualify its partial run."""
from pathlib import Path
from rc1_l3_review import load,sha,response,rows
from rc1_acceptance_review import audit_zero
from acceptance_extract import extract

NAME='matmul.accumulation_range'
LONG='kv.misdirect.cross_block'

def need(ok,reason):
    if not ok:raise ValueError('DEFERRED_PROFILE_'+reason)


def coverage(expected,sites,counts):
    expected=set(expected);sites=set(sites)
    missing={t for t in expected if not any(s==t or s.startswith(t+'/') for s in sites)}
    need(len(expected)==231 and len(sites)==176 and len(missing)==55,'EXACT_TARGET_COUNTS')
    need(all(t.startswith('visual.') for t in missing),'NON_VISUAL_TARGET_MISSING')
    need(counts['failed']==0 and counts['applied']==counts['consumed']==counts['restored']==2112,'WRITE_RECOVERY')
    return sorted(missing)


def review(window):
    w=Path(window);plan=load(w/'plan.json');state=load(w/'window-state.json');decision=load(w/'continue-0.json')
    failure=load(w/'executor-0-failed.json')
    need(failure['item']==NAME and failure['active'] is False and 'TRACE_TARGET_COVERAGE_INCOMPLETE' in failure['failure'],'FAILURE')
    need(decision['failure_sha256']==sha(w/'executor-0-failed.json') and decision['failed_item']==NAME and
         decision['blocked_names']==[NAME] and decision['decision']=='continue_unaffected' and decision['scope']=='item' and
         decision['followup_window']=='a13','REVIEW_DECISION')
    need(sorted(state.get('reviewed_blocked_names',[]))==sorted([NAME,LONG]) and audit_zero(load(w/'pause-0-audit.json'),[0,1]),'PAUSED_AUDIT')
    item=next(i for i in plan['items'] if i['name']==NAME);need(item['profile']=='text','ORIGINAL_PROFILE')
    p=w/plan['output']/NAME.replace('.','_');u=p/(NAME.replace('.','_')+'-q0')
    enabled=response(u/'inject.json');shown=rows(response(p/'show.json'),[0,1]);query=rows(response(u/'query.json'),[0,1]);clean=rows(response(u/'clean.json'),[0,1])
    pages=iter(sorted((u/'acceptance-trace').glob('raw-*.json'),key=lambda f:int(f.stem.split('-')[-1])))
    def rpc(action,payload):
        r=load(next(pages));need(r['payload']==payload,'TRACE_PAYLOAD');return r['response']
    proof=extract(enabled,members=[0,1],rpc=rpc,save=lambda *args:None);need(next(pages,None) is None,'EXTRA_PAGES')
    required={};missing={}
    for rank in (0,1):
        expected=[t['name'] for t in shown[rank]['value']['targets']];t=proof['review']['ranks'][rank]
        missing[str(rank)]=coverage(expected,t['sites'],t['counts']);required[str(rank)]=sorted(expected)
        q=query[rank]['value'];need({v['name'] for v in q['targets']}==set(expected),'QUERY_TARGETS')
        need(all(v['applied']==v['consumed']==v['failed']==0 for v in q['targets'] if v['name'] in missing[str(rank)]),'VISUAL_EXECUTED')
        need(clean[rank]['value']['restored'] is True,'CLEAN')
    return dict(public_name=NAME,status='UNREGISTERED_REQUIRES_FULL_RECOLLECTION',window=str(w),
        failure_sha256=sha(w/'executor-0-failed.json'),decision_sha256=sha(w/'continue-0.json'),
        reason='Pure-text requests did not execute the visual targets on the unified instance.',
        required_profile='vision',required_target_names=required,missing_targets=missing,followup_window='a13',qualification_granted=False)


def review_long(window):
    from rc1_long_request import prove
    w=Path(window);decision=load(w/'continue-1.json');failure=load(w/'executor-1-failed.json')
    need(failure['item']==LONG and failure['active'] is False and 'REAL_POSITION_THRESHOLD_NOT_CROSSED' in failure['failure'],'LONG_FAILURE')
    need(decision['failure_sha256']==sha(w/'executor-1-failed.json') and decision['failed_item']==LONG and
         decision['blocked_names']==[NAME,LONG] and decision['decision']=='continue_unaffected' and decision['scope']=='named_group' and
         decision['followup_window']=='a13','LONG_DECISION')
    need(audit_zero(load(w/'pause-1-audit.json'),[0,1]),'LONG_AUDIT')
    plan=load(w/'plan.json');item=next(i for i in plan['items'] if i['name']==LONG);need(item['profile']=='8k','LONG_PROFILE')
    u=w/plan['output']/LONG.replace('.','_')/(LONG.replace('.','_')+'-q2')
    enabled=response(u/'inject.json');folder=w/'cross-block-failure-trace'
    pages=iter(sorted(folder.glob('raw-*.json'),key=lambda f:int(f.stem.split('-')[-1])))
    def rpc(action,payload):
        r=load(next(pages));need(r['payload']==payload,'LONG_TRACE_PAYLOAD');return r['response']
    trace=extract(enabled,members=[0,1],rpc=rpc,save=lambda *args:None);need(next(pages,None) is None,'LONG_EXTRA_PAGES')
    fault=load(u/'fault/0-4.json');need(fault['response']['status']=='NONFINITE_RESULT' and 'usage' not in fault['response'],'LONG_MISSING_USAGE')
    proof=prove(fault,load(u/'baseline/0-4.json'),trace,[0,1])
    need(proof['prompt_tokens']==4670,'LONG_ORIGINAL_TOKEN_COUNT')
    for rank in (0,1):
        c=trace['review']['ranks'][rank]['counts']
        need(c['applied']==c['consumed']==c['restored']==256 and c['failed']==0,'LONG_RECOVERY')
    return dict(public_name=LONG,status='UNREGISTERED_REQUIRES_FULL_RECOLLECTION',window=str(w),
        failure_sha256=sha(w/'executor-1-failed.json'),decision_sha256=sha(w/'continue-1.json'),
        reason='Attributed nonfinite reply omits usage; actual long input is proven by paired usage and same-request KV page positions.',
        length_proof=proof,required_profile='8k',followup_window='a13',qualification_granted=False)


def replacement(deferred,record):
    name=deferred['public_name']
    need(record['public_name']==name and name in (NAME,LONG) and record['status']=='REVIEW_PASSED','REPLACEMENT_ITEM')
    need(record['profile']==deferred['required_profile'] and Path(record['originals']['window']).name==deferred['followup_window'],'REPLACEMENT_PROFILE')
    need(len(record['cycles'])==8,'FULL_RECOLLECTION')
    for cycle in record['cycles']:
        need({r['rank'] for r in cycle['ranks']}=={0,1},'REPLACEMENT_RANKS')
        for r in cycle['ranks']:
            if name==LONG:
                need(len(cycle.get('long_request_proofs',[]))==2 and all(p['tokens'] in (4,8) and
                     p['baseline']['prompt_tokens']==p['fault']['prompt_tokens']==p['restored']['prompt_tokens']>4096
                     for p in cycle['long_request_proofs']),'REPLACEMENT_LONG_INPUTS')
                continue
            expected=set(deferred['required_target_names'][str(r['rank'])]);sites=r['trace']['sites']
            need({t['name'] for t in r['targets']}==expected and all(any(s==t or s.startswith(t+'/') for s in sites) for t in expected),'REPLACEMENT_FULL_TARGETS')
    return dict(public_name=name,failed_window=deferred['window'],replacement_window=record['originals']['window'],full_recollection=True)
