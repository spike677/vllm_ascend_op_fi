"""Per-capability environment states. No state grants L3 qualification."""
import hashlib
import json


STATES = ('validated', 'available_unvalidated', 'unavailable', 'unknown')
ALLOWED = frozenset(('validated', 'available_unvalidated'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def assess(*, checks, environment, validation=None):
    """Positive probes require explicit evidence; missing data is not a pass.

    Validation must bind this exact environment, capability, recipe, targets and
    product identity, all of which belong in `environment`. Source SHA alone is
    never validation. The caller supplies reviewed validation records, not user
    request fields. Missing validation still permits a fully probed environment.
    """
    identity = fingerprint(environment)
    checks = list(checks)
    failed = [c for c in checks if c.get('status') == 'FAIL']
    unknown = [c for c in checks if c.get('status') not in ('PASS', 'FAIL')]
    complete = bool(checks) and bool(environment) and all(c.get('evidence') for c in checks)
    if failed:
        state, reason = 'unavailable', failed[0].get('reason', 'ENVIRONMENT_CONTRACT_FAILED')
    elif unknown or not complete:
        state, reason = 'unknown', (unknown[0].get('reason') if unknown else None) or 'ENVIRONMENT_PROBE_INCOMPLETE'
    else:
        validated = (isinstance(validation, dict) and validation.get('status') == 'PASSED'
            and validation.get('environment_sha256') == identity
            and isinstance(validation.get('evidence_sha256'), str)
            and len(validation['evidence_sha256']) == 64
            and all(c in '0123456789abcdef' for c in validation['evidence_sha256']))
        state = 'validated' if validated else 'available_unvalidated'
        reason = None if validated else 'ENVIRONMENT_NOT_YET_VALIDATED'
    return dict(state=state, allowed=state in ALLOWED, reason=reason, checks=checks,
                environment=environment, environment_sha256=identity,
                validation=validation if state == 'validated' else None, qualification_granted=False)


def aggregate(rows, members):
    """Worst rank state wins; membership is exact, recipe join is caller-owned."""
    if (not isinstance(rows, list) or len(rows) != len(members)
        or any(not isinstance(r, dict) or type(r.get('rank')) is not int for r in rows)
        or sorted(r['rank'] for r in rows) != sorted(members)):
        return dict(state='unknown', allowed=False, reason='ENVIRONMENT_RANK_SET_UNPROVEN', qualification_granted=False)
    states = [r.get('environment', {}).get('state') for r in rows]
    for state in ('unavailable', 'unknown', 'available_unvalidated', 'validated'):
        if state in states or state == 'unknown' and any(s not in STATES for s in states):
            bad = next((r for r in rows if r.get('environment', {}).get('state') == state), {})
            return dict(state=state, allowed=state in ALLOWED,
                reason=bad.get('environment', {}).get('reason') or ('ENVIRONMENT_PROBE_INCOMPLETE' if state == 'unknown' else None),
                ranks=rows, qualification_granted=False)
    raise AssertionError('unreachable')
