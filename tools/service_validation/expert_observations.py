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


def _stack(bins, report, rank, dispatch):
    from fault_injection.b3.service_expert_layers import decode_layers
    paths, layers = dispatch['paths'], dispatch['layers']
    _check(paths == report['paths'] and len(paths) == len(layers) > 1
           and layers == list(range(len(paths))) and set(paths) == set(report['by_path']),
           'LAYER_PATHS')
    visits = decode_layers(report, rank, paths)
    mode = dispatch['mode']
    for layer, path, steps in zip(layers, paths, visits, strict=True):
        proof = report['by_path'][path]
        for row in steps:
            _check([r['role'] for r in row['reads']] == ['w13','w2'], 'LAYER_ROLES')
            for read in row['reads']:
                _check(read['consumer_reads'] == 1 and read['source_intact'] is True, 'LAYER_READ')
                key = (layer, layer, 'bound', read['role'])
                valid = read['valid']
                eligible = valid
                restored = None
                if mode == 'previous':
                    eligible = read['eligible']
                    restored = read['restored']
                    _check(eligible == row['adjacent'] and type(restored) is int
                           and restored == read['changed'], 'LAYER_RESTORE')
                elif read['role'] == 'w2' and dispatch['unit'] == 'producer':
                    _check(read['reason'] == 'FUSED_SOURCE_UNEXPOSED', 'LAYER_FUSED')
                    eligible = 0
                    bins[key]['opaque_steps'] += 1
                elif mode == 'shared_int8':
                    _check(sum(d['local'] for d in read['domains']) == valid, 'LAYER_MEMBERS')
                    eligible = sum(d['local'] for d in read['domains'] if d['members'] >= 2)
                _put(bins, key, valid=valid, eligible=eligible, changed=read['changed'], restored=restored)
        for role in ('w13','w2'):
            n = bins[layer, layer, 'bound', role]
            _check(n['changed'] == proof['changed'][role] and n['valid'] == proof['active_pairs']
                   and n['records'] == len(steps), 'LAYER_COUNTS')


def observe(protocol, public, response, *, dispatch=None):
    """Return evidence only. A zero without any eligible position is a skip."""
    if protocol not in ('q4-ep-stack', 'q4-ep-all', 'q4-ep-previous', 'v41-batched-routed', 'v41-batched-shared'):
        return {}
    name = public.split('.')[-1]
    if protocol != 'q4-ep-stack' and name not in ('input_buffer_swap', 'scale_transfer_corruption'):
        return {}
    previous = name == 'input_buffer_swap'
    ranks = [w['rank'] for w in response['identity']]
    _check(ranks and len(set(ranks)) == len(ranks)
           and [r['rank'] for r in response['ranks']] == ranks, 'GROUP')
    out = []
    for item in response['ranks']:
        rep = item['value']['report']
        bins = defaultdict(Counter)
        if protocol == 'q4-ep-stack':
            _check(dispatch is not None, 'LAYER_DISPATCH')
            _stack(bins, rep, item['rank'], dispatch)
        elif protocol == 'v41-batched-shared':
            _shared(bins, rep, previous)
        else:
            _routed(bins, rep, previous, protocol.startswith('q4-'))
        _check(bins and all(b['records'] for b in bins.values()), 'EMPTY')
        rows = []
        for (logical, physical, mapping, role), counts in sorted(bins.items()):
            status = ('fused_source_unexposed' if counts.get('opaque_steps') else
                      'changed' if counts['changed'] else 'eligible_unchanged'
                      if counts['eligible'] else 'no_eligible_rows')
            rows.append(dict(logical=logical, physical=physical, mapping=mapping,
                             reader=role, observation=status, **counts))
        out.append(dict(rank=item['rank'], reads=rows))
    return dict(expert_observations=out)
