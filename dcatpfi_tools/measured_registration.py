"""Recompute separated recovery measurements from SHA-checked cycle originals.

Called only after the original cycle/scope identity association is verified.
No daily clean flag, historical canary, or PASSED summary substitutes for this.
"""
from .records import Refusal
from .effect_recovery import review_recovery
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED


def verify(record,cycle,scope,*,base=None):
    if cycle.get('recovery_protocol')!=MEASURED or scope.get('recovery_protocol')!=MEASURED:
        raise Refusal('MEASURED_RECOVERY_PROTOCOL_ASSOCIATION_REQUIRED')
    for key in ('mechanism','implementation_sha256','deployment_sha256'):
        if record.get(key)!=cycle.get(key):raise Refusal('MEASURED_RECOVERY_IDENTITY_MISMATCH:'+key)
    if scope.get('owner')!=cycle.get('owner') or scope.get('index')!=cycle.get('cycle_index'):
        raise Refusal('MEASURED_RECOVERY_OWNER_CYCLE_MISMATCH')
    if 'service_baseline' in cycle:
        from .service_baseline import expand
        try:cycle=expand(cycle,base)
        except ValueError as error:raise Refusal(str(error)) from error
    expected=record.get('expected_ranks')
    workers=cycle.get('workers',[])
    if not expected or sorted(w.get('rank',-1) for w in workers)!=sorted(expected):
        raise Refusal('MEASURED_RECOVERY_ALL_RANKS_REQUIRED')
    result=review_recovery(cycle)
    if result['status']!='PASSED':
        raise Refusal('MEASURED_RECOVERY_NOT_EXACT:'+','.join(result['issues']))
    for worker in workers:
        phases={p['phase']:p for p in worker.get('phases',[])}
        ids={}
        for phase in ('baseline','fault','off','health'):
            rows=phases.get(phase,{}).get('logits',[])
            if not rows or any(type(r.get('request_id'))is not str or not r['request_id'] for r in rows):
                raise Refusal('MEASURED_RECOVERY_ACTUAL_REQUEST_IDS_REQUIRED')
            ids[phase]={r['request_id'] for r in rows}
        if any(ids[a]&ids[b] for a,b in (('baseline','off'),('fault','off'),('off','health'))):
            raise Refusal('MEASURED_RECOVERY_NEW_REQUEST_AFTER_CLEAN_REQUIRED')
    return result
