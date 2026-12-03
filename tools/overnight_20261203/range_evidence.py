"""Explicitly distinguish one invalid harness attempt from product observations."""
import json
from pathlib import Path, PurePosixPath

INVALID_BATCH_WINDOW = 'range-b8-q1796330070687885329'


def invalid_batch_attempt(window, item):
    if Path(window).name != INVALID_BATCH_WINDOW or item.get('mechanism') != 'quant.batch_shared_scale':
        return False
    p = Path(item['path'])
    if item['path'].startswith('/evidence/'):
        p = Path(window) / 'service' / Path(*PurePosixPath(item['path']).relative_to('/evidence').parts)
    # Never let a ledger entry redirect evidence reads outside its own window.
    if not p.resolve().is_relative_to(Path(window).resolve() / 'service'):
        raise ValueError('NIGHT_EVIDENCE_PATH_OUTSIDE_WINDOW')
    row = json.loads(p.read_bytes())
    reply = row.get('enable', {})
    audit = row.get('audit', [])
    refusals = reply.get('refusals', [])
    if (row.get('status') != 'STRUCTURED_ENABLE_REFUSAL' or reply.get('exit_code') != 4
            or reply.get('refusal_codes') != ['CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED']
            or sorted(r.get('rank', -1) for r in refusals) != [0, 1]
            or any(r.get('code') != 'CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED' for r in refusals)
            or sorted(r.get('rank', -1) for r in audit) != [0, 1]
            or any(r.get(k) != 0 for r in audit for k in ('leases','owners','bindings','wrappers'))
            or row.get('readiness_after_clean', {}).get('ready') is not True
            or row.get('readiness_after_clean', {}).get('recovery_required') is not False
            or row.get('fault')
            or row.get('recovery_error') not in (None, "ValueError('CONCURRENT_CONTROL_GROUP_MISMATCH')")):
        raise ValueError('NIGHT_INVALID_BATCH_ATTEMPT_NEEDS_REVIEW')
    return True
