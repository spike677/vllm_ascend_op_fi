"""Review structural gates separately from explicitly reviewed text semantics."""
import argparse,hashlib,json
from pathlib import Path


def signature(row):return [(r['rank'],r['steps']) for r in row['ranks']]
def answers(row):return [(o['choices'][0]['text'],o['choices'][0]['logprobs']['tokens']) for o in row['outputs']]
def finite(row):return all(t['nan']==t['positive_inf']==t['negative_inf']==0 for r in row['ranks'] for s in r['steps'] for t in s.values())


def review(report):
    issues=[];counts=[];rows={r['stage']:r for r in report['runs']}
    if report['status']!='COMPLETED_PENDING_REVIEW':issues.append('RUN_INCOMPLETE')
    if not report.get('engine_client_type','').endswith('.InprocClient'):issues.append('INPROC_CLIENT_UNPROVEN')
    for stage in ('baseline','baseline_repeat','fault','fault_repeat','off','health'):
        if stage not in rows:issues.append('MISSING_'+stage)
        elif [r['rank'] for r in rows[stage]['ranks']]!=[0,1] or any(not r['steps'] for r in rows[stage]['ranks']):issues.append('RANK_STEPS_MISSING_'+stage)
    if not issues:
        for stage in ('baseline','baseline_repeat','off','health'):
            if signature(rows[stage])!=signature(rows['baseline']):issues.append('FULL_HASH_DIFFER_'+stage)
            if not finite(rows[stage]):issues.append('NONFINITE_'+stage)
        if answers(rows['fault'])!=answers(rows['fault_repeat']):issues.append('FAULT_ANSWER_NOT_REPEATABLE')
        if report['case']=='under4' and not all(finite(rows[s]) for s in ('fault','fault_repeat')):issues.append('UNDER4_NONFINITE')
    for scope in report.get('scopes',[]):
        if report['mode']=='PRODUCT_4_TOKEN':
            requests=scope.get('status',{}).get('requests',[])
            if not requests:issues.append('REQUEST_COVERAGE_MISSING')
            for req in requests:
                for rank in req['ranks']:
                    c=rank['coverage'];counts.append(dict(owner=scope.get('owner_index'),rank=rank['rank'],**c))
            recovery=scope.get('disable',{}).get('recovery',{})
            if not all(recovery.get(k) is True for k in ('bytes_restored','resources_zero','canary_exact','restored')):issues.append('PRODUCT_RECOVERY_INCOMPLETE')
            cleanup=scope.get('cleanup') or []
            if len(cleanup)!=2 or not all(r.get('leases')==r.get('owners')==0 for r in cleanup):issues.append('RESOURCES_NOT_ZERO')
        else:
            for rank in scope.get('cleanup',[]):
                counts.append(dict(owner=scope.get('owner'),rank=rank['rank'],**rank['counts']))
                if not rank['resources_zero']:issues.append('RESOURCES_NOT_ZERO')
    if len(report.get('scopes',[]))!=2:issues.append('TWO_OWNERS_REQUIRED')
    for c in counts:
        keys=('eligible','applied','changed','consumed','restored')
        if not c['eligible'] or c['failed'] or len({c[k] for k in keys})!=1:issues.append('COVERAGE_STRICT_EQUALITY_FAILED')
    return dict(structural_passed=not issues,issues=sorted(set(issues)),counts=counts,
                semantic_status='REVIEW_REQUIRED',qualified_for_capture=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
    root=Path(__file__).parent/'evidence'/a.attempt;raw=(root/'evidence/report.json').read_bytes()
    result=review(json.loads(raw));result['report_sha256']=hashlib.sha256(raw).hexdigest()
    (root/'review.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='counts'},indent=2))
