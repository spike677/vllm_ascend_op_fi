"""Canonical full-tensor hashes, keyed by real request and generation position."""
import hashlib, json


def fingerprint(phase):
    from dcatpfi_tools.hidden_rows import normalized
    if phase.get('observation_errors'):
        raise ValueError('PHASE_OBSERVATION_ERRORS')
    rows = []
    for row in phase['logits']:
        digest = row.get('sha256') or row.get('statistics', {}).get('fault_sha256')
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError('FULL_LOGITS_SHA_REQUIRED')
        rows.append(dict(logical_request=row['logical_request'], position=row['position'],
                         prefix_sha256=row['prefix_sha256'], sha256=digest))
    rows.sort(key=lambda row: (row['logical_request'], row['position']))
    if not rows or len({(r['logical_request'], r['position']) for r in rows}) != len(rows):
        raise ValueError('EXACT_PHASE_POSITIONS_REQUIRED')
    hidden = normalized(phase['hidden_calls'])
    if not hidden:
        raise ValueError('FULL_HIDDEN_REQUIRED')
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(logits_sha256=digest(rows), hidden_sha256=digest(hidden), positions=len(rows),
                requests=len({r['logical_request'] for r in rows}))


def compare(actual, expected):
    if sorted(row['rank'] for row in actual) != [0, 1] or set(expected) != {'0', '1'}:
        raise ValueError('EXACT_EQUIVALENCE_RANKS_REQUIRED')
    result = {}
    for row in actual:
        rank = str(row['rank']); result[rank] = fingerprint(row['phase'])
        if result[rank] != expected[rank]:
            raise ValueError('FORMAL_PHASE_BITWISE_MISMATCH:' + rank + ':' + json.dumps(result[rank]))
    return result
