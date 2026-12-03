"""Additional P4 evidence checks. Does not promote a development run to L3."""
import argparse
import hashlib
import json
import re
from pathlib import Path

COUNTERS = ('observed', 'eligible', 'attempted', 'applied', 'changed',
            'consumed', 'restored', 'failed')


def require(value, code):
    if not value:
        raise ValueError(code)


def check_counts(c):
    require(all(type(c.get(k)) is int and c[k] >= 0 for k in COUNTERS),
            'EIGHT_NONNEGATIVE_INTEGER_COUNTS_REQUIRED')
    require(c['changed'] <= c['applied'] <= c['attempted'] <= c['eligible'] <= c['observed']
            and c['eligible'] == c['attempted'] == c['applied'] == c['consumed'] == c['restored']
            and c['failed'] == 0, 'COVERAGE_NOT_CLOSED')


def full_trace(observation):
    require(observation.get('all_finite') is True, 'FINITE_COMPLETE_CANARY_REQUIRED')
    trace = observation.get('output')
    if observation.get('canary_protocol')=='SERIAL_B1_FIXED_PROMPT_ORDER_V1':
        require(isinstance(trace,list) and len(trace)==8 and all(isinstance(r,list) and len(r)==4 for r in trace),
                'B8_SERIAL_FOUR_STEPS_PER_PROMPT_REQUIRED')
        trace=[step for prompt in trace for step in prompt]
    else:
        require(observation.get('completed') is True, 'FINITE_COMPLETE_CANARY_REQUIRED')
        require(isinstance(trace, list) and len(trace) == 4, 'FOUR_FULL_OUTPUT_STEPS_REQUIRED')
    for step in trace:
        require(step.get('finite') is True and all(
            isinstance(step.get(k), str) and re.fullmatch('[0-9a-f]{64}', step[k])
            for k in ('hidden', 'logits')), 'FULL_HIDDEN_LOGITS_DIGEST_REQUIRED')
    return trace


def closure(data):
    scopes = data.get('scopes', [])
    require(len(scopes) == 2, 'TWO_OWNERS_REQUIRED')
    previous_workers = None
    previous_owners = set()
    result = []
    for scope in scopes:
        workers = sorted(scope['workers'], key=lambda w: w['rank'])
        require([w['rank'] for w in workers] == [0, 1], 'TP2_WORKER_IDENTITIES_REQUIRED')
        for w in workers:
            require(all(w.get(k) for k in ('model_instance_id', 'process_start_identity',
                    'worker_start_identity')) and type(w.get('pid')) is int,
                    'WORKER_LIFETIME_IDENTITY_MISSING')
        if previous_workers is not None:
            require(workers == previous_workers, 'WORKERS_CHANGED_BETWEEN_OWNERS')
        previous_workers = workers
        unregister = scope['disable']['cleanup']['unregister']
        require(len(unregister) == 2, 'UNREGISTER_ALL_RANKS_REQUIRED')
        owners = set()
        for row in unregister:
            worker = row['worker']
            require(worker in workers, 'CLEANUP_WORKER_IDENTITY_MISMATCH')
            owner = row['response']['provider_state'].get('owner')
            require(isinstance(owner, str) and owner and owner not in previous_owners,
                    'OWNER_LIFETIME_REUSED')
            owners.add(owner)
        require(len({r['worker']['rank'] for r in unregister}) == 2,
                'UNREGISTER_DUPLICATE_RANK')
        previous_owners.update(owners)
        for request in scope['requests']:
            ranks = request['result']['ranks']
            require(sorted(r['rank'] for r in ranks) == [0, 1], 'REQUEST_RANK_SET_INVALID')
            for rank in ranks:
                check_counts(rank['coverage'])
        if scope.get('recovery_trace') is not None:
            from public_trace import verify
            verify(scope['recovery_trace'])
        if scope.get('batch_recovery_trace') is not None:
            from public_trace import verify
            require(scope['batch_recovery_trace'].get('request_mode')=='B8_REQUEST_LIST',
                    'BATCH_RECOVERY_REQUEST_MODE_INVALID')
            verify(scope['batch_recovery_trace'])
        canary = scope['disable']['canary']
        before = sorted(canary['before'], key=lambda r: r['rank'])
        after = sorted(canary['after'], key=lambda r: r['rank'])
        require([r['rank'] for r in before] == [0, 1] == [r['rank'] for r in after],
                'RECOVERY_RANK_SET_INVALID')
        for b, a in zip(before, after):
            require(len(b['observations']) >= 2 and len(a['observations']) >= (1 if scope.get('recovery_trace') else 2),
                    'OFF_AND_HEALTH_OBSERVATIONS_REQUIRED')
            traces = [full_trace(x) for x in b['observations'][-2:] + a['observations'][-2:]]
            require(all(t == traces[0] for t in traces), 'OFF_HEALTH_FULL_OUTPUT_NOT_EXACT')
        result.append(dict(scope=scope['scope'], workers=workers, runtime_owners=sorted(owners),
                           off_full_exact=True, health_full_exact=True))
    return result


def join_effect_workers(effect, scopes):
    expected=scopes[0]['workers']
    require(len(effect.get('scopes',[]))==2,'EFFECT_TWO_OWNERS_REQUIRED')
    for scope in effect['scopes']:
        require(sorted(scope.get('worker_identity',[]),key=lambda r:r['rank'])==expected,
                'EFFECT_WORKERS_DIFFER_FROM_RECOVERY')


def review(receipt, manifest, effect=None, *, projection_proof=False):
    from tools.review_product_mode import review as base_review
    raw = Path(receipt).read_bytes()
    data = json.loads(raw)
    manifest_raw = Path(manifest).read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    require(data.get('source_manifest_sha256') == manifest_sha, 'RECEIPT_SOURCE_MANIFEST_MISMATCH')
    base = base_review(data)
    extra = closure(data)
    operator_proof=None
    if projection_proof:
        from projection_evidence import review as review_projection
        operator_proof=review_projection(data)
    user_effect = None
    if effect is not None:
        from tools.product_effect_probe import summarize, verify
        effect_raw = Path(effect).read_bytes()
        obj = json.loads(effect_raw)
        require(obj['identity'].get('source_manifest_sha256') == manifest_sha
                and obj['identity'].get('mechanism') == data['mechanism'], 'EFFECT_IDENTITY_MISMATCH')
        join_effect_workers(obj,extra)
        user_effect = summarize(obj, effect_raw)
        verify(user_effect)
    return dict(status='DEVELOPMENT_PUBLIC_REVIEW_PASSED', mechanism=data['mechanism'],
                source_manifest_sha256=manifest_sha, receipt_sha256=hashlib.sha256(raw).hexdigest(),
                effect_sha256=hashlib.sha256(Path(effect).read_bytes()).hexdigest() if effect else None,
                scopes=extra, base_review=base, user_effect=user_effect,operator_proof=operator_proof,
                qualification_granted=False, final_identity_verified=False,
                remaining=['P4_FINAL_IDENTITY_AND_OPERATOR_EFFECT_REVIEW', 'P2_L3_AND_DCAT_USER_PATH'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('receipt', type=Path)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--effect', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--projection-proof',action='store_true')
    a = p.parse_args()
    result = review(a.receipt, a.manifest, a.effect,projection_proof=a.projection_proof)
    result['reviewer_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with a.output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'mechanism', 'source_manifest_sha256')}))
