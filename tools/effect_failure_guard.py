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
    from dcatpfi_tools.hidden_rows import normalized
    from dcatpfi_tools.records import canonical,hexsha
    if any(sorted(r.get('rank',-1) for r in rows)!=[0,1] for rows in (before,after)):
        raise ValueError('FAILURE_GUARD_OBSERVATION_RANKS')
    proof=dict(workers=[])
    independent=[]
    for first in before:
        last=next(r for r in after if r['rank']==first['rank'])
        if (last.get('retained_tensor_bytes')!=0 or last.get('full_logits_persisted') is not False
                or len(last.get('phases',[]))!=1):raise ValueError('FAILURE_GUARD_OBSERVER_NOT_CLOSED')
        base=[p for p in first['phases'] if p['phase']=='baseline']
        if len(base)!=1:raise ValueError('FAILURE_GUARD_BASELINE_REQUIRED')
        # An independently installed canary observer has no old CPU reference.
        # Its baseline rows contain actual hashes, not comparison statistics.
        # Compare those originals directly; never invent a statistics record.
        current=last['phases'][0]
        if current['phase']=='baseline':
            def rows(phase):
                out={}
                for row in phase.get('logits',[]):
                    key=(row['logical_request'],row['position']);nf=row.get('nonfinite',{})
                    if (key in out or not hexsha(row.get('sha256')) or not row.get('prefix_sha256')
                            or type(nf.get('elements')) is not int or nf['elements']<=0
                            or any(type(nf.get(k)) is not int or nf[k]!=0 for k in ('nan','posinf','neginf'))):
                        raise ValueError('FAILURE_GUARD_FULL_LOGITS_REQUIRED')
                    out[key]={k:row.get(k,[]) for k in ('sha256','prefix_sha256','image_identifiers','nonfinite')}
                if not out:raise ValueError('FAILURE_GUARD_FULL_LOGITS_REQUIRED')
                return out
            left,right=rows(base[0]),rows(current)
            if left!=right:raise ValueError('FAILURE_GUARD_LOGITS_CHANGED')
            def hidden(phase):
                calls=phase.get('hidden_calls',[])
                if (not calls or {(r['logical_request'],r['generation_position']) for c in calls for r in c.get('requests',[])}!=set(left)
                        or any(not c.get('tensors') or any(not hexsha(t.get('sha256'))
                            or t.get('nonfinite',{}).get('elements',0)<=0
                            or any(t.get('nonfinite',{}).get(k)!=0 for k in ('nan','posinf','neginf')) for t in c['tensors']) for c in calls)):
                    raise ValueError('FAILURE_GUARD_FULL_HIDDEN_REQUIRED')
                return normalized(calls)
            if canonical(hidden(base[0]))!=canonical(hidden(current)):
                raise ValueError('FAILURE_GUARD_HIDDEN_CHANGED')
            independent.append(dict(rank=first['rank'],positions=len(left),comparison='FULL_BYTES_SHA256_NO_TOLERANCE'))
            continue
        proof['workers'].append(dict(rank=first['rank'],phases=[copy.deepcopy(base[0]),
            dict(copy.deepcopy(last['phases'][0]),phase='repeat1')]))
    if independent:
        if proof['workers']:raise ValueError('FAILURE_GUARD_MIXED_OBSERVATION_KINDS')
        return dict(status='PASSED',issues=[],ranks=independent)
    return validate_case_baseline(proof)


def canary_capture(boot,send):
    boot('effect_raw_install',owner='failure-guard-'+uuid.uuid4().hex)
    try:
        boot('effect_raw_begin',phase='baseline');reply=send();boot('effect_raw_end')
    finally:workers=boot('effect_raw_close')
    return dict(workers=workers,reply=reply)


def recover(*,suite,boot,service,send_canary,canary_reference,root,index,formal=False):
    record=dict(schema='dcat.profile.failure_recovery.v1',before=suite('audit'))
    try:
        clean_ranks(record['before'])
        if formal:
            record['formal_before']=suite('formal_audit')
            rows=record['formal_before']
            if (sorted(r.get('rank',-1) for r in rows)!=[0,1] or
                    any(r.get('mode')!='PRODUCT_REGISTERED' or r.get('permit_present') is not False for r in rows)):
                raise ValueError('FAILURE_GUARD_FORMAL_NO_PERMIT_REQUIRED')
            record['remove_permit']=dict(skipped=True,reason='FORMAL_NO_PERMIT_OBSERVED_ALL_RANKS')
        else:record['remove_permit']=boot('remove_permit')
        record['canary']=canary_capture(boot,send_canary)
        record['canary_review']=same_observation(canary_reference['workers'],record['canary']['workers'])
        record['baseline_checkpoint']=service.checkpoint('failed-item-'+str(index))
        record['after']=suite('audit');clean_ranks(record['after'])
        if formal:
            record['formal_after']=suite('formal_audit')
            if record['formal_after']!=record['formal_before']:
                raise ValueError('FAILURE_GUARD_FORMAL_IDENTITY_CHANGED')
        record['safe_to_continue']=True
    except Exception as error:
        record.update(safe_to_continue=False,error=str(error))
        raise
    finally:
        ref=original(root/('failure-recovery-'+str(index)+'.json'),record)
    return ref
