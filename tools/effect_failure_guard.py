"""Test-only failure containment. Never resets a Runtime or clears a live lease."""
import copy,uuid
from .effect_service_session import original


def clean_ranks(rows):
    if sorted(r.get('rank',-1) for r in rows)!=[0,1]:raise ValueError('FAILURE_GUARD_TWO_RANKS_REQUIRED')
    if any(type(r.get(k)) is not int or r[k]!=0 for r in rows for k in ('leases','owners','bindings','wrappers')):
        raise ValueError('FAILURE_GUARD_RESOURCES_REMAIN')
    return True


def same_observation(before,after):
    """Review view only; preserve both original observations without relabeling them."""
    from dcatpfi_tools.service_baseline import validate_case_baseline
    if sorted(r.get('rank',-1) for r in after)!=[0,1]:raise ValueError('FAILURE_GUARD_OBSERVATION_RANKS')
    proof=dict(workers=[])
    for first in before:
        last=next(r for r in after if r['rank']==first['rank'])
        if (last.get('retained_tensor_bytes')!=0 or last.get('full_logits_persisted') is not False
                or len(last.get('phases',[]))!=1):raise ValueError('FAILURE_GUARD_OBSERVER_NOT_CLOSED')
        base=[p for p in first['phases'] if p['phase']=='baseline']
        if len(base)!=1:raise ValueError('FAILURE_GUARD_BASELINE_REQUIRED')
        proof['workers'].append(dict(rank=first['rank'],phases=[copy.deepcopy(base[0]),
            dict(copy.deepcopy(last['phases'][0]),phase='repeat1')]))
    return validate_case_baseline(proof)


def canary_capture(boot,send):
    boot('effect_raw_install',owner='failure-guard-'+uuid.uuid4().hex)
    try:
        boot('effect_raw_begin',phase='baseline');reply=send();boot('effect_raw_end')
    finally:workers=boot('effect_raw_close')
    return dict(workers=workers,reply=reply)


def recover(*,suite,boot,service,send_canary,canary_reference,root,index):
    record=dict(schema='dcat.profile.failure_recovery.v1',before=suite('audit'))
    clean_ranks(record['before'])
    record['remove_permit']=boot('remove_permit')
    record['canary']=canary_capture(boot,send_canary)
    record['canary_review']=same_observation(canary_reference['workers'],record['canary']['workers'])
    record['baseline_checkpoint']=service.checkpoint('failed-item-'+str(index))
    record['after']=suite('audit');clean_ranks(record['after'])
    record['safe_to_continue']=True
    return original(root/('failure-recovery-'+str(index)+'.json'),record)
