"""Review a proposed or real API response; not an API/runtime adapter.

Actual NPU request termination, rank agreement, recovery and service liveness
must be tested separately. CPU fixtures never satisfy that gate.
"""
import json
import re


def _invalid_constant(value):
    raise ValueError('B3_NONSTANDARD_JSON_NUMBER:' + value)


def review(body, *, request_id, expected_ranks):
    data = json.loads(body, parse_constant=_invalid_constant)
    if (type(data) is not dict or data.get('object') != 'dcatpfi.fault_result'
            or data.get('status') != 'NONFINITE_RESULT'
            or data.get('request_id') != request_id):
        raise ValueError('B3_NONFINITE_RESPONSE_IDENTITY')
    if data.get('choices') != []:
        raise ValueError('B3_NONFINITE_MUST_NOT_FABRICATE_ANSWER')
    fault = data.get('fault', {})
    if (fault.get('code') != 'INJECTED_NONFINITE_LOGITS'
            or fault.get('injection_attribution') != 'PROVEN'
            or not re.fullmatch(r'[a-f0-9]{64}', fault.get('recipe_sha256', ''))):
        raise ValueError('B3_NONFINITE_ATTRIBUTION_REQUIRED')
    ranks = fault.get('ranks')
    if (type(expected_ranks) is not list or not expected_ranks
            or any(type(r) is not int for r in expected_ranks)
            or len(set(expected_ranks)) != len(expected_ranks)
            or type(ranks) is not list
            or any(type(r) is not dict or type(r.get('rank')) is not int for r in ranks)
            or sorted(r['rank'] for r in ranks) != sorted(expected_ranks)):
        raise ValueError('B3_NONFINITE_RANK_SET')
    seen = 0
    for r in ranks:
        if r.get('request_id') != request_id:
            raise ValueError('B3_NONFINITE_RANK_REQUEST_MISMATCH')
        if not re.fullmatch(r'[a-f0-9]{64}', r.get('evidence_sha256', '')):
            raise ValueError('B3_NONFINITE_EVIDENCE_SHA_REQUIRED')
        for key in ('nan', 'posinf', 'neginf'):
            count = r.get(key)
            if type(count) is not int or count < 0:
                raise ValueError('B3_NONFINITE_COUNTER_INVALID')
            seen += count
    if not seen:
        raise ValueError('B3_NONFINITE_NOT_OBSERVED')
    # Reject nested nonfinite numeric fields too, including a JSON overflow
    # such as 1e999 which parse_constant does not cover.
    json.dumps(data, allow_nan=False)
    return dict(status='RESPONSE_SCHEMA_VALID', api_integration_proven=False,
                npu_validation=False, recovery_proven=False)
