"""PLAN-v1.1: pre-injection observations; output checks do not prove state cleanup."""
import hashlib
import json
import math
import statistics

POLICY = 'engineering_observed_clean'
CRITERIA = 'PLAN-v1.1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def scores(result, members):
    rows = result.get('nll_scores')
    if not rows:
        raise ValueError('P3_FIXED_PREFIX_SCORES_MISSING')
    keys, groups, bitwise = [], {}, []
    for row in rows:
        key = (row['choice_index'], row['position'], row['token_id'], row['prefix_sha256'])
        if key in keys:
            raise ValueError('P3_DUPLICATE_SCORE_POSITION')
        keys.append(key)
        ranks = row.get('rank_scores', [])
        if sorted(r['rank'] for r in ranks) != sorted(members):
            raise ValueError('P3_SCORE_RANK_COVERAGE')
        values = [(r.get('status'), r.get('logprob'), r.get('logits_sha256')) for r in ranks]
        if len(set(values)) != 1:
            raise ValueError('P3_SCORE_RANK_DISAGREEMENT')
        status, lp, sha = values[0]
        if status != 'FINITE' or type(lp) not in (int, float) or not math.isfinite(lp) or not isinstance(sha, str) or len(sha) != 64:
            raise ValueError('P3_NONFINITE_NLL_UNDEFINED')
        groups.setdefault(str(row['choice_index']), []).append(-lp)
        bitwise.append((key, values[0]))
    return digest(keys), {k: statistics.mean(v) for k, v in groups.items()}, digest(bitwise)


def _output(result, members):
    if result.get('nonfinite') is not False:
        raise ValueError('P3_OUTPUT_NONFINITE_OR_UNKNOWN')
    sha = result.get('output_sha256')
    if not isinstance(sha,str) or len(sha)!=64:
        raise ValueError('P3_OUTPUT_FINGERPRINT_REQUIRED')
    ids = result.get('request_ids')
    if not ids or len(set(ids))!=len(ids):
        raise ValueError('P3_FRESH_REQUEST_IDENTITIES_REQUIRED')
    rows = result.get('output',{}).get('logits',[])
    if sorted(r.get('rank') for r in rows)!=sorted(members):
        raise ValueError('P3_OUTPUT_WORKER_COVERAGE')
    return sha,set(ids)


def calibrate(warmup, rounds, identity, members):
    # Kept as an API name for callers; this records observations, not tolerances.
    if not identity or len(rounds)!=3 or not members or len(set(members))!=len(members):
        raise ValueError('P3_EXACT_THREE_BASELINES_REQUIRED')
    seen=set()
    for result in [warmup,*rounds]:
        _,ids=_output(result,members)
        if seen & ids:raise ValueError('P3_CLEAN_REQUEST_REUSED')
        seen.update(ids)
    stable=len({r['output_sha256'] for r in rounds})==1
    value=dict(schema='p3.clean-observation.v1.1',criteria_version=CRITERIA,
        identity=identity,members=list(members),warmup_count=1,baseline_count=3,
        warmup=warmup,baselines=rounds,classification_before_arm=True,
        method='bitwise' if stable else 'observed_fluctuation_function_check',
        reference_output_sha256=rounds[0]['output_sha256'],
        interpretation='Three independent clean observations; no numerical acceptance interval.')
    return dict(value,sha256=digest(value))


def assess(result,envelope,identity,members,*,phase):
    if phase not in ('restored','fault'):raise ValueError('P3_RECOVERY_PHASE')
    if digest({k:v for k,v in envelope.items() if k!='sha256'})!=envelope.get('sha256'):
        raise ValueError('P3_CALIBRATION_SHA_CHANGED')
    if envelope.get('schema')!='p3.clean-observation.v1.1' or envelope.get('classification_before_arm') is not True:
        raise ValueError('P3_PREINJECTION_OBSERVATION_REQUIRED')
    if envelope['identity']!=identity or envelope['members']!=list(members):
        raise ValueError('P3_CALIBRATION_IDENTITY_CHANGED')
    sha,ids=_output(result,members)
    old={rid for r in [envelope['warmup'],*envelope['baselines']] for rid in r['request_ids']}
    if ids & old:raise ValueError('P3_FRESH_REQUEST_REQUIRED')
    exact=sha==envelope['reference_output_sha256']
    passed=exact if envelope['method']=='bitwise' else True
    return dict(criteria_version=CRITERIA,method=envelope['method'],passed=passed,
        bitwise_proven=exact,request_success=True,output_finite=True,
        fresh_request=True,calibration_sha256=envelope['sha256'],
        output_changed=not exact,internal_recovery_claimed=False,
        interpretation='Output check only; all-worker cleanup and polluted-state evidence remain required.')
