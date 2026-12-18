"""Break down already reviewed expert receipts by actual rank and reader.

One entry contains a cumulative report from each worker. Read the last one
only. Never add a rank-local count to another rank's evidence of a change.
"""
from collections import Counter, defaultdict


def _check(ok, why):
    if not ok:
        raise ValueError('EXPERT_OBSERVATION_' + why)


def _put(bins, key, *, valid, eligible, changed, restored=None):
    _check(all(type(n) is int for n in (valid, eligible, changed))
           and 0 <= changed <= eligible <= valid, 'ROWS')
    counts = bins[key]
    counts.update(records=1, active_records=int(valid > 0), valid=valid,
                  eligible=eligible, changed=changed)
    if restored is not None:
        _check(type(restored) is int and changed <= restored <= eligible, 'RESTORED')
        counts.update(restored=restored)


def _shared(bins, report, previous):
    for step in report['batch_axis']['steps']:
        for logical, physical, mapping, rows, pairs, changes, _ in step['reads']:
            _check(set(changes) == {'gate', 'down'}, 'SHARED_ROLES')
            for role, delta in changes.items():
                _put(bins, (logical, physical, mapping, role), valid=rows,
                     eligible=pairs if previous else rows, changed=delta)
    ev = report['events']
    _check(sum(n['records'] for n in bins.values()) == ev['target_reads'], 'READS')
    if previous:
        _check(sum(n['changed'] for n in bins.values())
               == ev['borrowed_rows'] == ev['restored_rows'], 'SHARED_RESTORE')
    else:
        _check(sum(n['changed'] for n in bins.values()) == ev['scaled_rows'], 'SCALED')


def _routed(bins, report, previous, ep):
    for route in report['records' if ep else 'routes']:
        # A single local selection, no logical-layer replay in this EP receipt.
        layer = (None, None, 'selected') if ep else (
            route['layer'], route['physical'], route['mapping'])
        _check([r['role'] for r in route['reads']] == ['w13', 'w2'], 'ROUTED_ROLES')
        for r in route['reads']:
            _check(r['consumer_reads'] == 1 and r['source_intact'] is True, 'READ')
            if previous:
                _check(r['eligible'] == route['adjacent'] and type(r['restored']) is int,
                       'ADJACENT')
            _put(bins, layer + (r['role'],), valid=r['valid'],
                 eligible=r['eligible'] if previous else r['valid'], changed=r['changed'],
                 restored=r['restored'] if previous else None)
    if ep:
        for role in ('w13', 'w2'):
            n = bins[None, None, 'selected', role]
            _check(n['changed'] == report['changed'][role]
                   and n['valid'] == report['active_pairs'], 'OWNER')
    else:
        ev = report['events']
        _check(sum(n['records'] for n in bins.values()) == ev['readers'], 'READS')
        _check(sum(n['changed'] for n in bins.values()) == sum(report['changed_rows'].values()),
               'ROUTE_TOTAL')
        if previous:
            _check(sum(n['restored'] for n in bins.values()) == ev['restored'], 'RESTORE_TOTAL')


def observe(protocol, public, response):
    """Return evidence only. A zero without any eligible position is a skip."""
    if protocol not in ('q4-ep-all', 'q4-ep-previous', 'v41-batched-routed', 'v41-batched-shared'):
        return {}
    name = public.split('.')[-1]
    if name not in ('input_buffer_swap', 'scale_transfer_corruption'):
        return {}
    previous = name == 'input_buffer_swap'
    ranks = [w['rank'] for w in response['identity']]
    _check(ranks and len(set(ranks)) == len(ranks)
           and [r['rank'] for r in response['ranks']] == ranks, 'GROUP')
    out = []
    for item in response['ranks']:
        rep = item['value']['report']
        bins = defaultdict(Counter)
        if protocol == 'v41-batched-shared':
            _shared(bins, rep, previous)
        else:
            _routed(bins, rep, previous, protocol.startswith('q4-'))
        _check(bins and all(b['records'] for b in bins.values()), 'EMPTY')
        rows = []
        for (logical, physical, mapping, role), counts in sorted(bins.items()):
            status = ('changed' if counts['changed'] else 'eligible_unchanged'
                      if counts['eligible'] else 'no_eligible_rows')
            rows.append(dict(logical=logical, physical=physical, mapping=mapping,
                             reader=role, observation=status, **counts))
        out.append(dict(rank=item['rank'], reads=rows))
    return dict(expert_observations=out)
