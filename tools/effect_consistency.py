"""Test-tool compatibility import for the installable evidence reviewer."""
from dcatpfi_tools.effect_consistency import fingerprint, review_three, review_processes, review_files as review_automatic_files


def review_files(raw,*,base=None):
    """B.2 test evidence uses the installed measured gate, not a fake canary."""
    import hashlib,json
    from pathlib import Path
    from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO,MEASURED,policy
    scopes=raw.get('scopes',[])+([raw['reopen_scope']] if raw.get('reopen_scope') else [])
    protocols={policy(s.get('recovery_protocol',AUTO)) for s in scopes}
    if protocols=={AUTO} or not protocols:return review_automatic_files(raw,base=base)
    if protocols!={MEASURED}:raise ValueError('MIXED_CYCLE_RECOVERY_PROTOCOLS')
    records=[];refs=[]
    for scope in scopes:
        ref=scope['effect_raw'];p=Path(ref['path'])
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=ref['sha256']:
            raise ValueError('CYCLE_EFFECT_RAW_SHA_MISMATCH')
        records.append(json.loads(p.read_bytes()));refs.append(ref)
    first=records[0]
    record=dict(mechanism=raw['identity']['mechanism'],implementation_sha256=raw['implementation_sha256'],
        deployment_sha256=first['deployment_sha256'],expected_ranks=[0,1],recovery_protocol=MEASURED)
    from dcatpfi_tools.consistency_gate import verify_scopes
    verify_scopes(record,records,raw,refs,base=base)
    if raw.get('cross_process_only') is True:
        if len(records)!=1 or first.get('cross_process_only')is not True:
            raise ValueError('CROSS_PROCESS_SINGLE_CYCLE_REQUIRED')
        from dcatpfi_tools.service_baseline import expand,verify_closing
        from dcatpfi_tools.effect_recovery import review_recovery
        verify_closing(first,raw.get('service_closing'),base)
        expanded=expand(first,base)
        issues=fingerprint(expanded)['issues']+review_recovery(expanded)['issues']
        return dict(status='NOT_PASSED' if issues else 'PENDING_CROSS_PROCESS_COMPARISON',issues=sorted(set(issues)))
    return review_three(records,service_closing=raw.get('service_closing'),base=base)
