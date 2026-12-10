"""PLAN-v1: fixed three-baseline output policy; internal recovery stays strict."""
import hashlib
import json
import math
import statistics

POLICY = 'window_three_baselines'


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


def calibrate(warmup, rounds, identity, members):
    if not identity or len(rounds) != 3 or not members or len(set(members)) != len(members):
        raise ValueError('P3_EXACT_THREE_BASELINES_REQUIRED')
    if any(r.get('nonfinite') is not False for r in [warmup, *rounds]):
        raise ValueError('P3_BASELINE_NONFINITE_OR_UNKNOWN')
    parsed = [scores(r, members) for r in rounds]
    if any(p[0] != parsed[0][0] or p[1].keys() != parsed[0][1].keys() for p in parsed):
        raise ValueError('P3_BASELINE_PREFIX_OR_ORDER_CHANGED')
    deterministic = len({(r['output_sha256'], p[2]) for r, p in zip(rounds, parsed)}) == 1
    ranges = {}
    for request in parsed[0][1]:
        values = [p[1][request] for p in parsed]
        reference = values[0]
        ranges[request] = dict(reference_nll=reference, baseline_nll=values,
            min_delta_nll=min(values)-reference, max_delta_nll=max(values)-reference)
    value = dict(schema='p3.window-output-recovery.v1', identity=identity, members=list(members),
        warmup_count=1, baseline_count=3, warmup=warmup, baselines=rounds,
        method='bitwise' if deterministic else 'observed_per_request_nll_range',
        reference_key=parsed[0][0], score_sha256=parsed[0][2], requests=ranges,
        reference_output_sha256=rounds[0]['output_sha256'],
        interpretation='Observed three-round range; no probabilistic or qualification claim.')
    return dict(value, sha256=digest(value))


def assess(result, envelope, identity, members, *, phase):
    if phase not in ('restored', 'fault'):
        raise ValueError('P3_RECOVERY_PHASE')
    if digest({k:v for k,v in envelope.items() if k != 'sha256'}) != envelope.get('sha256'):
        raise ValueError('P3_CALIBRATION_SHA_CHANGED')
    if envelope['identity'] != identity or envelope['members'] != list(members):
        raise ValueError('P3_CALIBRATION_IDENTITY_CHANGED')
    if result.get('nonfinite') is not False:
        raise ValueError('P3_OUTPUT_NONFINITE_OR_UNKNOWN')
    key, nll, score_sha = scores(result, members)
    if key != envelope['reference_key'] or nll.keys() != envelope['requests'].keys():
        raise ValueError('P3_FIXED_PREFIX_OR_ORDER_CHANGED')
    rows = []
    for request, limits in envelope['requests'].items():
        delta = nll[request] - limits['reference_nll']
        within = limits['min_delta_nll'] <= delta <= limits['max_delta_nll']
        rows.append(dict(choice_index=int(request), delta_nll=delta,
            ppl_ratio=math.exp(delta) if delta < 709 else None, within_range=within,
            min_delta_nll=limits['min_delta_nll'], max_delta_nll=limits['max_delta_nll']))
    exact = result['output_sha256'] == envelope['reference_output_sha256'] and score_sha == envelope['score_sha256']
    passed = exact if envelope['method'] == 'bitwise' else all(r['within_range'] for r in rows)
    return dict(method=envelope['method'], passed=passed, bitwise_proven=exact,
        tolerance_recovery=phase == 'restored' and envelope['method'] != 'bitwise' and passed,
        request_success=True, output_finite=True, requests=rows, calibration_sha256=envelope['sha256'],
        effect_below_noise=phase == 'fault' and envelope['method'] != 'bitwise' and all(r['within_range'] for r in rows),
        internal_recovery_claimed=False)
