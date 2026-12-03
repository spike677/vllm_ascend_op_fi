"""Exact historical comparisons, with prompt/reference/position prerequisites."""
from .questions import manifest
from ._vendor.effect_offline_summary import summarize


def _positions(record):
    result = {}
    for worker in record['workers']:
        for phase in worker['phases']:
            if phase['phase'] not in ('fault', 'fault_tf'):
                continue
            for row in phase.get('logits', []):
                key = (worker['rank'], phase['phase'], row['logical_request'], row['position'])
                if key in result:
                    raise ValueError('EFFECT_COMPARISON_DUPLICATE_POSITION')
                result[key] = dict(prefix_sha256=row['prefix_sha256'], statistics=row.get('statistics'),
                                   sha256=row.get('sha256'), teacher_forcing=phase['teacher_forcing'])
    if not result:
        raise ValueError('EFFECT_COMPARISON_POSITIONS_REQUIRED')
    return result


def exact_validation(current, historical):
    expected = manifest('validation4')
    for record in (current, historical):
        q = record['questions']
        if (q.get('measurement_suite', 'validation4') != 'validation4'
                or q.get('sha256') != expected['sha256']
                or any(q.get(k) != expected[k] for k in ('questions','generation_tokens','temperature','seed'))):
            raise ValueError('EFFECT_HISTORICAL_COMPARISON_REQUIRES_ORIGINAL_FOUR')
    if current['mechanism'] != historical['mechanism']:
        raise ValueError('EFFECT_COMPARISON_MECHANISM_MISMATCH')
    def references(record):
        rows = {w['rank']: w['references'] for w in record['workers']}
        if len(rows) != len(record['workers']):
            raise ValueError('EFFECT_COMPARISON_DUPLICATE_RANK')
        return rows
    if references(current) != references(historical):
        raise ValueError('EFFECT_COMPARISON_REFERENCE_OR_PROMPT_MISMATCH')
    before, after = _positions(historical), _positions(current)
    if before.keys() != after.keys():
        raise ValueError('EFFECT_COMPARISON_POSITION_SET_MISMATCH')
    if any(before[k]['prefix_sha256'] != after[k]['prefix_sha256'] for k in before):
        raise ValueError('EFFECT_COMPARISON_PREFIX_MISMATCH')
    differences = [dict(rank=k[0], phase=k[1], logical_request=k[2], position=k[3])
                   for k in before if before[k] != after[k]]
    a, b = summarize(current), summarize(historical)
    # Owners identify measurement sessions, not mathematical results.
    for summary in (a,b):
        summary.pop('owner', None)
        # The optional tool measures real forced decode. Legacy API prompt-NLL
        # is a separate prefill measurement, and is not claimed by this package.
        summary.pop('api_prompt_nll', None)
        summary.pop('api_prompt_nll_reason', None)
    changed = [k for k in a if a[k] != b[k]]
    return dict(status='EXACT_MATCH' if not differences and not changed else 'MISMATCH_REQUIRES_INVESTIGATION',
                question_manifest_sha256=expected['sha256'], positions=len(before),
                differing_positions=differences, differing_metrics=changed,
                excluded_measurement='API_PROMPT_NLL_PREFILL_NOT_COLLECTED',
                tolerance=0, algorithm_adjustment_allowed=False, qualification_granted=False)
