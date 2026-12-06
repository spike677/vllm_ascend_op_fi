"""Review fresh daily CFE checks; never issue acceptance qualification."""
from queue_policy import target_counts_valid


def review(baseline, repeated, fault, restored, status, audit, members):
    groups=(baseline,repeated,fault,restored)
    if not baseline or any(len(rows)!=len(baseline) for rows in groups):
        raise ValueError('DAILY_REQUEST_SET_MISMATCH')
    for doc in (status,audit):
        rows=doc.get('ranks',[])
        if (doc.get('exit_code')!=0 or len(rows)!=len(members) or
                sorted(r.get('rank',-1) for r in rows)!=sorted(members) or
                any(r.get('ok') is not True for r in rows)):
            raise ValueError('DAILY_RANK_SET_OR_REPLY')
    stable=all(not a['nonfinite'] and not b['nonfinite'] and a['choices']==b['choices']
               for a,b in zip(baseline,repeated))
    exact=all(not a['nonfinite'] and not b['nonfinite'] and a['choices']==b['choices']
              for a,b in zip(baseline,restored))
    counts=all(target_counts_valid(r['value']) for r in status['ranks'])
    clean=[]
    for r in audit['ranks']:
        a=r['value']
        valid=(a['owner'] is None and not a['recovery_required'] and
               all(a[k]==0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions',
                                      'hccl_state','hccl_buffer_bytes')))
        clean.append(dict(rank=r['rank'],clean=valid,recovery_required=a['recovery_required']))
    changed=sum(a['choices']!=b['choices'] and not b['nonfinite'] for a,b in zip(baseline,fault))
    nonfinite=sum(b['nonfinite'] for b in fault)
    passed=stable and exact and counts and all(r['clean'] for r in clean) and changed+nonfinite>0
    return dict(status='PASSED' if passed else 'FAILED',baseline_repeat_exact=stable,
                answer_recovery_exact=exact,real_consumer_counts_valid=counts,
                finite_answer_changes=changed,nonfinite_fault_requests=nonfinite,audit=clean,
                measurement_enabled=False,qualification_granted=False,
                full_logits_recovery_verified=False,
                evidence_scope='FRESH_DAILY_CFE_SHORT_ANSWER_EFFECT_AND_CLEAN')
