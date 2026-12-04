"""Recompute the v1 consistency gate from hashed originals, not PASSED flags."""
from pathlib import Path
from .records import Refusal, load, hexsha, sha_file, COUNTS
from .effect_consistency import review_three, review_processes


def verify(record, base, *, acceptance_only=False):
    base=Path(base)
    def original(ref):
        if not isinstance(ref,dict) or not ref.get('path') or not hexsha(ref.get('sha256')):
            raise Refusal('CONSISTENCY_ORIGINAL_REQUIRED')
        p=Path(ref['path']);p=p if p.is_absolute() else base/p
        if not p.is_file() or sha_file(p)!=ref['sha256']:raise Refusal('CONSISTENCY_ORIGINAL_SHA_MISMATCH')
        return load(p)
    bundle=original(record.get('consistency'))
    if bundle.get('schema')!='dcat.tool_consistency.bundle.v1':raise Refusal('CONSISTENCY_SCHEMA')
    for key in ('mechanism','class_id','implementation_sha256','deployment_sha256'):
        if bundle.get(key)!=record.get(key):raise Refusal('CONSISTENCY_IDENTITY_MISMATCH:'+key)
    cycles=[original(x) for x in bundle.get('cycles',[])]
    if len(cycles)!=3:raise Refusal('CONSISTENCY_THREE_CYCLES_REQUIRED')
    if [c.get('cycle_index') for c in cycles]!=[0,1,2]:raise Refusal('CONSISTENCY_DISTINCT_CYCLE_INDICES_REQUIRED')
    for cycle in cycles:
        for key in ('mechanism','implementation_sha256','deployment_sha256'):
            if cycle.get(key)!=record.get(key):raise Refusal('CONSISTENCY_CYCLE_IDENTITY_MISMATCH:'+key)
    for reason in (bundle.get('documented_no_effect') or {}).values():
        if not isinstance(reason,dict) or not reason.get('reason'):raise Refusal('CONSISTENCY_NO_EFFECT_REASON_REQUIRED')
        original(dict(path=reason.get('evidence_path'),sha256=reason.get('evidence_sha256')))
    checked=review_three(cycles,documented_no_effect=bundle.get('documented_no_effect'),
        service_closing=bundle.get('service_closing'),base=base)
    if checked['status']!='PASSED':raise Refusal('CONSISTENCY_NOT_PASSED:'+','.join(checked['issues']))
    raw=original(bundle.get('product_effect_raw'))
    if any('service_baseline' in cycle for cycle in cycles):
        if raw.get('service_closing') != bundle.get('service_closing'):
            raise Refusal('CONSISTENCY_CLOSING_REFERENCE_MISMATCH')
    verify_scopes(record,cycles,raw,bundle['cycles'],base=base)
    if acceptance_only:
        return dict(status='PASSED',same_process=checked,qualification_granted=False)
    cross=[original(x) for x in bundle.get('cross_process',[])]
    if len(cross)!=2:raise Refusal('CONSISTENCY_NEW_PROCESS_PROOF_REQUIRED')
    metadata=load(Path(__file__).with_name('metadata.json'))['mechanisms']
    classes={m['mechanism']:m['class_id'] for m in metadata}
    for cycle in cross:
        if classes.get(cycle.get('mechanism'))!=record['class_id']:raise Refusal('CONSISTENCY_CROSS_PROCESS_WRONG_CLASS')
        for key in ('implementation_sha256','deployment_sha256'):
            if cycle.get(key)!=record.get(key):raise Refusal('CONSISTENCY_CROSS_PROCESS_IDENTITY_MISMATCH')
    if record['mechanism']=='15.alias_detach' and any(c.get('mechanism')!='15.alias_detach' for c in cross):
        raise Refusal('ALIAS15_OWN_CROSS_PROCESS_PROOF_REQUIRED')
    cross_check=review_processes(*cross,service_closings=bundle.get('cross_process_closings'),base=base)
    if cross_check['status']!='PASSED':raise Refusal('CONSISTENCY_CROSS_PROCESS_NOT_PASSED:'+','.join(cross_check['issues']))
    return dict(status='PASSED',same_process=checked,cross_process=cross_check,qualification_granted=False)


def verify_scopes(record,cycles,raw,refs,*,base=None):
    scopes=raw.get('scopes',[])+([raw['reopen_scope']] if raw.get('reopen_scope') else [])
    if not cycles or len(scopes)!=len(cycles):raise Refusal('CONSISTENCY_RECOVERY_CYCLE_COUNT_MISMATCH')
    for i,(scope,cycle) in enumerate(zip(scopes,cycles)):
        if (scope.get('index')!=i or scope.get('owner')!=cycle['owner'] or scope.get('worker_identity')!=cycle['worker_identity']
                or scope.get('effect_raw',{}).get('sha256')!=refs[i]['sha256']):
            raise Refusal('CONSISTENCY_SCOPE_ASSOCIATION_MISMATCH')
        ranks=scope.get('evidence',{}).get('ranks',[])
        if sorted(r.get('rank',-1) for r in ranks)!=[0,1]:raise Refusal('CONSISTENCY_RECOVERY_RANKS')
        from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import policy,AUTO,MEASURED
        protocol=policy(record.get('recovery_protocol',AUTO))
        if protocol==MEASURED:
            from .measured_registration import verify as verify_measurement
            verify_measurement(record,cycle,scope,base=base)
        for r in ranks:
            fields=('consumer','bytes_restored','resources_zero')+(('canary_exact',) if protocol==AUTO else ())
            if r.get('owner')!=scope['owner'] or any(r.get(k) is not True for k in fields):
                raise Refusal('CONSISTENCY_CYCLE_RECOVERY_UNPROVEN')
            if protocol==MEASURED and r.get('canary_exact') is not None:
                raise Refusal('MEASURED_RECOVERY_MUST_NOT_CLAIM_AUTOMATIC_CANARY')
            c=r.get('counts',{})
            if any(type(c.get(k)) is not int or c[k]<0 for k in COUNTS):
                raise Refusal('CONSISTENCY_CYCLE_COVERAGE_UNPROVEN')
            if c['eligible']==0:
                worker=next(w for w in cycle['workers'] if w['rank']==r['rank'])
                observations=[o for p in worker['phases'] if p['phase']=='fault' for o in p.get('hit_observations',[])]
                # review_three above verifies actual shard bounds, non-overlap,
                # exactly one owning rank and all observed nonowner calls.
                if (record['mechanism']!='external.row12_lm_head_weight' or c['observed']<=0
                        or any(c[k]!=0 for k in COUNTS if k!='observed')
                        or r.get('guard_reason')!='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
                        or r.get('target_token_ids')!=[10,11,12] or not observations
                        or any(o.get('vocab_ownership',{}).get('guard') is not True or o.get('hits') for o in observations)):
                    raise Refusal('CONSISTENCY_VOCAB_GUARD_UNPROVEN')
            elif not (c['observed']>=c['eligible'] and c['eligible']==c['attempted']==c['applied']==c['consumed']==c['restored']
                      and c['changed']<=c['applied'] and c['failed']==0):
                raise Refusal('CONSISTENCY_CYCLE_COVERAGE_UNPROVEN')
        if not scope.get('detached'):raise Refusal('CONSISTENCY_CYCLE_DETACH_UNPROVEN')
