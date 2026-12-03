"""Matched B8 control groups; request ordinal survives completion reordering."""
import threading
from concurrent.futures import ThreadPoolExecutor


def concurrent_control(send, prompt, sampling, count):
    if type(count) is not int or count < 2:
        raise ValueError('CONCURRENT_CONTROL_GROUP_REQUIRED')
    barrier = threading.Barrier(count)
    def one(index):
        barrier.wait(timeout=60)
        return dict(index=index, response=send(prompt, dict(sampling)))
    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(one, range(count)))


def response_map(rows):
    values = {}
    for row in rows:
        index = row.get('index')
        if type(index) is not int or index < 0 or index in values:
            raise ValueError('CONCURRENT_CONTROL_ORDINAL_INVALID')
        values[index] = row
    if set(values) != set(range(len(rows))):
        raise ValueError('CONCURRENT_CONTROL_ORDINAL_MISSING')
    return values


def paired_deltas(actual, baseline, normalize):
    a, b = response_map(actual), response_map(baseline)
    if set(a) != set(b) or any('response' not in r for r in b.values()):
        raise ValueError('CONCURRENT_CONTROL_GROUP_MISMATCH')
    return [normalize(a[i]['response']) != normalize(b[i]['response'])
            if 'response' in a[i] else None for i in sorted(a)]


def controls_equal(actual, baseline, normalize):
    values = paired_deltas(actual, baseline, normalize)
    return bool(values) and all(v is False for v in values)


def fault_deltas(actual, baseline, normalize, *, enabled):
    if not enabled:
        if actual:raise ValueError('FAULT_RESPONSES_WITHOUT_ENABLE')
        return []  # Refusal has no fault response; still compare OFF separately.
    return paired_deltas(actual, baseline, normalize)
