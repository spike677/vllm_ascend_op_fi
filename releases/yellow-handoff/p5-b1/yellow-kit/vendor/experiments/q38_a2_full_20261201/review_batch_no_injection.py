"""Independent no-injection diagnosis, never a Batch qualification grant."""
import argparse,hashlib,json
from pathlib import Path
from public_trace import validate_batch,equivalent
from recovery_request_rows import normalized
from batch_no_injection import memberships
from batch_layer_rows import first_difference


def review(record):
    if record.get('schema')!='dcat.b8.no_injection.contrast.v1' or record.get('fault_installed') is not False:
        raise ValueError('NO_INJECTION_PROVENANCE_REQUIRED')
    for field in ('before','after'):
        rows=record.get(field,[])
        if sorted(r.get('rank',-1) for r in rows)!=[0,1] or any(r.get('runtime_exists') is not False or r.get('bindings')!=0 or r.get('observer_active') is not False for r in rows):
            raise ValueError('NO_INJECTION_RUNTIME_OR_HOOK_AUDIT_FAILED:'+field)
    baseline=record['baseline']['normal'];validate_batch(baseline,finite=False);normalized(baseline)
    members=memberships(baseline);rows=[]
    for phase in record['phases']:
        trace=phase['trace'];validate_batch(trace,finite=False);normalized(trace)
        after=memberships(trace)
        changed=sum(members[k]!=after[k] for k in members)
        exact=equivalent(baseline,trace,batched=True)
        if phase.get('exact')!=exact or phase.get('positions_with_different_batch_size')!=changed:
            raise ValueError('NO_INJECTION_SUMMARY_CONTRADICTION')
        layer=first_difference(baseline,trace)
        def schedule(t):return [dict(rank=r['rank'],calls=[dict(call=i,requests=[dict(logical_request=v['logical_request'],position=v['position']) for v in r['request_rows'] if v['call']==i]) for i in sorted({v['call'] for v in r['request_rows']})]) for r in t]
        rows.append(dict(phase=phase['phase'],exact=exact,positions_with_different_batch_size=changed,
            baseline_schedule=schedule(baseline),contrast_schedule=schedule(trace),first_layer_difference=layer))
    if len(rows)!=3:raise ValueError('NO_INJECTION_CONTRAST_PHASES_INCOMPLETE')
    finite=all(t['finite'] is True for trace in [baseline]+[p['trace'] for p in record['phases']]
        for rank in trace for kind in ('hidden','logits') for step in rank[kind] for t in step)
    differences=[r for r in rows if not r['exact']]
    status=('NO_INJECTION_NONFINITE' if not finite else
        'NO_INJECTION_DIFFERENCE_WITHOUT_CHANGED_PARTITION' if any(not r['positions_with_different_batch_size'] for r in differences) else
        'DIFFERENT_BATCH_PARTITION_NOT_OBSERVED' if not any(r['positions_with_different_batch_size'] for r in rows) else
        'NO_INJECTION_BATCH_DEPENDENCE_OBSERVED' if differences else 'NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS')
    if status!=record['status']:raise ValueError('NO_INJECTION_CONCLUSION_CONTRADICTION')
    return dict(status=status,comparisons=rows,qualification_granted=False,
        recovery_tolerance_changed=False,seconds=record['seconds'],next_action='RESPONSIBLE_DECISION_REQUIRED' if differences or not finite
            else 'COLLECT_DIFFERENT_ACTUAL_PARTITIONS' if status=='DIFFERENT_BATCH_PARTITION_NOT_OBSERVED' else 'INVESTIGATE_A7E2_EVIDENCE_PATH')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('record',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw=a.record.read_bytes();result=review(json.loads(raw));result['original']=dict(path=str(a.record),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    result['reviewer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n');print(json.dumps({k:v for k,v in result.items() if k not in ('comparisons','original')}))
