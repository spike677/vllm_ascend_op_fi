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
    return visits


def shared_waves(layers, paths, cuts, waves, *, topk):
    """Reconcile cumulative rank-local packet changes at each query boundary.

    A domain covers just one scheduler. Codes and scales count physical
    expert slots. The emitter stores their union as changed, so intersection
    is derivable without assigning a slot to a particular HTTP response.
    """
    from fault_injection.b3.service_expert_join import roster, shared_read
    _check(len(cuts) == len(waves) > 0 and len(layers) == 2 and paths
           and len(set(paths)) == len(paths) and type(topk) is int and topk > 0,
           'SHARED_AXES')
    _check(all(len(table) == len(paths) and all(len(rows) == cuts[-1] for rows in table)
               for table in layers), 'SHARED_EXTENT')
    first = None
    out = []
    start = 0
    for wave, (end, counters) in enumerate(zip(cuts, waves, strict=True)):
        _check(type(end) is int and end >= start, 'SHARED_CUT')
        ranks = [Counter(hits=0, codes=0, scales=0, changed=0, both=0) for _ in layers]
        for seq in range(start, end):
            for layer, path in enumerate(paths):
                records = [table[layer][seq] for table in layers]
                if not layer:
                    extent = records[0]['extent']
                    _check(all(r['extent'] == extent for r in records), 'SHARED_FRAME')
                    roster(records, range(len(layers)), extent)
                shared_read(records)
                totals = Counter()
                for i, record in enumerate(records):
                    w13, w2 = record['reads']
                    _check(record['step'] == seq+1 and w13['role'] == 'w13'
                           and w13['consumer_reads'] == 1 and w13['source_intact'] is True
                           and w2['role'] == 'w2' and w2['changed'] == 0, 'SHARED_READER')
                    ranks[i]['hits'] += int(w13['changed'] > 0)
                    for d in w13['domains']:
                        totals[d['engine']] += d['local']
                        both = d['codes'] + d['scales'] - d['changed']
                        ranks[i].update(codes=d['codes'], scales=d['scales'],
                                        changed=d['changed'], both=both)
                        if both and first is None:
                            first = dict(wave=wave, step=seq+1, path=path, destination_index=i,
                                         source_engine=d['engine'], members=d['members'],
                                         tokens=d['tokens'], scale_bits=d['scale_bits'], both=both)
                _check(dict(totals) == {i:r['frame']['total']*topk
                                        for i,r in enumerate(records) if not r['frame']['dummy']},
                       'SHARED_ROUTE_COUNT')
        _check([r['hits'] for r in ranks] == counters['hits'] == counters['calls'],
               'SHARED_QUERY_DELTA')
        _check([dict(w13=r['changed'], w2=0) for r in ranks] == counters['delta'],
               'SHARED_CHANGE_DELTA')
        out.append(dict(wave=wave, prior_steps=start, steps=end-start, by_destination=ranks))
        start = end
    return dict(first_joint_read=first, waves=out, per_request_attribution=False)


def observe(protocol, public, response, *, dispatch=None, wave_boundaries=None):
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
    tables = []
    for item in response['ranks']:
        rep = item['value']['report']
        bins = defaultdict(Counter)
        if protocol == 'q4-ep-stack':
            _check(dispatch is not None, 'LAYER_DISPATCH')
            visits = _stack(bins, rep, item['rank'], dispatch)
            if wave_boundaries is not None:
                tables.append(visits)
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
    proof = dict(expert_observations=out)
    if wave_boundaries is not None:
        _check(protocol == 'q4-ep-stack' and dispatch['mode'] == 'shared_int8', 'SHARED_MODE')
        _check(dispatch['placement']['ep'] == ranks and
               all(w['replica']['engine'] == i and w['replica']['tp'] == [ranks[i]]
                   and w['replica']['dp'] == ranks for i, w in enumerate(response['identity'])),
               'SHARED_ENGINE_ORDER')
        cuts, waves = wave_boundaries
        joint = shared_waves(tables, dispatch['paths'], cuts, waves, topk=dispatch['k'])
        proof['shared_slots'] = dict(joint, destinations=ranks)
    return proof
