"""Reconcile local QSA work in a dedicated single-frontend DP2 service."""
from collections import Counter
import re

from .dedicated_review import require


def natural(n):
    return type(n) is int and n >= 0


def check_axis(report, engine, paths, shared, prior):
    """Reconstruct local effective rows from V2 spans, never from client batch size."""
    axis = report['replica_axis']
    steps = axis['steps']
    require(axis['engine'] == engine and natural(axis['engine']) and
            natural(axis['omitted']) and axis['omitted'] == 0 and
            0 <= len(steps) == report['steps'] == report['events'].get('steps', 0) <= 96
            and steps[:len(prior.get('steps', []))] == prior.get('steps', [])
            and all(natural(axis[k]) and axis[k] >= prior.get(k, 0)
                    for k in ('dummy', 'no_forward')), 'DP_QUERY_SEQUENCE')
    requests, fields, members, hits = {}, {}, Counter(), 0
    valid = multi = 0
    for step in steps:
        counts, keys, slots = step['counts'], step['requests'], step['slots']
        n = len(counts)
        require(0 < n <= 8 and all(natural(v) and v for v in counts)
                and n == len(keys) == len(set(keys)) == len(slots) == len(set(slots))
                and all(re.fullmatch('[a-f0-9]{64}', k) for k in keys)
                and all(natural(v) and v < 8 for v in slots), 'DP_QUERY_ROWS')
        for key, slot in zip(keys, slots, strict=True):
            require(requests.setdefault(key, slot) == slot, 'DP_QUERY_STATE_SLOT')
        valid += sum(counts)
        members[str(n)] += 1
        multi += n > 1
        if shared and n > 1:
            evidence = step.get('shared_fields', {})
            require(set(evidence) == paths, 'DP_QUERY_SHARED_SET')
            for path, change in evidence.items():
                codes, scales, pair = change
                union = codes + scales - pair
                require(all(natural(v) for v in change) and pair <= min(codes, scales)
                        and union <= sum(counts), 'DP_QUERY_SHARED_FIELDS')
                hits += union > 0
                totals = fields.setdefault(path, [0, 0, 0])
                for i, value in enumerate(change):
                    totals[i] += value
        else:
            require('shared_fields' not in step, 'DP_QUERY_FALSE_BATCH')
    require(not report['open_step'] and not report['recovery_required'], 'DP_QUERY_INCOMPLETE')
    if not steps:
        require(not report['readers'] and not any(report['attempts'].values())
                and not any(report['events'].values()) and all(not report[k] for k in
                ('producer_members', 'physical_reads', 'valid_rows', 'physical_rows', 'changed_rows',
                 'multi_reads', 'multi_changed_rows', 'routes', 'route_sizes'))
                and not any(report['reader_routes'].values()), 'DP_QUERY_IDLE_WRITE')
    else:
        reported = report['producer_members']
        require(set(reported) == set(members) and all(
                n * len(paths) <= 2 * reported[k] <= 2 * n * len(paths)
                for k, n in members.items()), 'DP_QUERY_BATCH')
        require(all(report['physical_reads'][p] == len(steps) and report['valid_rows'][p] == valid
                    and report['multi_reads'].get(p, 0) == multi for p in paths), 'DP_QUERY_READS')
        if shared:
            require(hits == report['attempts']['hits'] and all(
                    v[0] + v[1] - v[2] == report['changed_rows'][p]
                    for p, v in fields.items()), 'DP_QUERY_CHANGE')
    return set(requests), dict(engine=engine, requests=len(requests), valid=valid,
        steps=len(steps), multi=multi, dummy=axis['dummy'], no_forward=axis['no_forward'],
        batch_counts=dict(members), changed_fields=fields)


def check_routing(domains, expected):
    left, right = domains
    require(not left.intersection(right) and len(left) + len(right) == expected, 'DP_QUERY_TRAFFIC')


def last_read(previous, prepared, final):
    """A query is sampled before the drain. Dummy V2 calls can finish later."""
    require(len(previous) == len(prepared) == len(final) == 2, 'DP_QUERY_LAST_MEMBERS')
    extra = []
    for engine, phases in enumerate(zip(previous, prepared, final, strict=True)):
        counts = []
        stable = []
        for record in phases:
            axis = record['replica_axis']
            require(axis['engine'] == engine and axis['omitted'] == 0 and natural(axis['dummy']),
                    'DP_QUERY_LAST_RANK')
            counts.append(axis['dummy'])
            stable.append(dict(record, replica_axis=dict(axis, dummy=0)))
        require(counts == sorted(counts) and stable[0] == stable[1] == stable[2],
                'DP_QUERY_LAST_READ')
        extra.append(dict(query=counts[0], prepared=counts[1], final=counts[2]))
    return extra
