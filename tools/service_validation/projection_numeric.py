"""Validate bounded producer samples separately from ordinary dual-entry results."""
import math


def check(ok, code):
    if not ok:
        raise ValueError('NUMERIC_' + code)


def scope(profile, names):
    from dcatpfi_tools.service_projection_measurement import select
    from fault_injection.b3.service_catalogue import CONTRACTS
    subset = select(profile, profile['protocol'], CONTRACTS)
    check(set(subset) <= set(names), 'UNDECLARED')
    return subset


def check_rounding(item):
    d = item['rounding']
    n = item['elements']
    m = item['cpu_code_difference']
    routed = item.get('routed')
    gate_gain = 'shared_gate' in item and 'fixed' in item
    if gate_gain:
        check(routed is None and item['members'] >= 1 and d['valid_rows'] == item['rows'][0]
              and 'gain_changes' in item['fixed'], 'GAIN_DOMAIN')
    check((len(item['sampled']) == item['members'] if routed is None else
           0 < len(item['sampled']) <= item['members']) and (gate_gain or item['members'] >= 2) and len(item['consumers']) == 1
          and type(d['valid_rows']) is int and item['members'] <= d['valid_rows'] <= min(item['rows'][0],2048)
          and d['width'] == (routed['width'] if routed is not None else
                             item['shared_gate']['width'] if 'shared_gate' in item else 1280)
          and 0 < d['width'] <= 5120 and n == d['width'] * len(item['sampled']), 'DIVISION_DOMAIN')
    stages = ('reproduced_division','reproduced_round','reproduced_cast','mixed_stage','unresolved')
    counters = ('quotient_fp32_delta','quotient_code_delta','device_round_code_delta',
                'cast_code_delta','device_ties','device_round_delta_at_tie','replay_code_delta',
                'reference_ties','differing_at_reference_tie','differing_at_device_tie')
    check(all(type(d[k]) is int and 0 <= d[k] <= n for k in stages + counters)
          and sum(d[k] for k in stages) == m
          and d['unresolved'] <= d['replay_code_delta']
          and d['reproduced_division'] <= d['quotient_code_delta'] <= d['quotient_fp32_delta']
          and d['reproduced_cast'] <= d['cast_code_delta']
          and d['reproduced_round'] <= d['device_round_code_delta']
          and d['device_round_delta_at_tie'] <= min(d['device_ties'],d['device_round_code_delta'])
          and d['differing_at_reference_tie'] <= min(m,d['reference_ties'])
          and d['differing_at_device_tie'] <= min(m,d['device_ties']), 'DIVISION_COUNTS')
    err = d['max_abs_quotient_delta']
    dist = d['max_half_distance']
    check(math.isfinite(err) and err >= 0 and ((err == 0) == (d['quotient_fp32_delta'] == 0))
          and (dist is None if not m else dist is not None and 0 <= dist <= .5),
          'DIVISION_DISTANCE')


def gate_samples(report, dispatch, mode, paths):
    """Rebuild the earliest eligible call per logical layer and actual route."""
    from itertools import accumulate
    edges = {r['layer']:r for r in dispatch['readers']}
    gates = {r['gate'] for r in edges.values()}
    downstream = {r['down'] for r in edges.values()}
    steps = report['batch_axis']['steps']
    ev = report['events']
    check(dispatch['reader_kind'] == 'shared_a8_tp' and dispatch['affected'] == ['gate']
          and len(gates) == len(downstream) == len(edges) == len(dispatch['readers'])
          and gates.isdisjoint(downstream) and gates | downstream == paths
          and all(r['activation'] == 'npu_dequant_swiglu_quant' and
                  r['join'] == 'torch._foreach_add[0][0]' for r in edges.values()), 'GATE_SCOPE')
    check(len(steps) == ev['steps'] and ev['joins'] == ev['gate_activations'] == ev['target_reads']
          == len(steps)*len(edges) and ev['readers'] == 2*ev['joins']
          and ev['fused_source_unavailable'] == ev['joins'] and not ev['failed'], 'GATE_UNCLOSED')
    expected = {}
    for step, batch in enumerate(steps,1):
        if mode == 'shared_int8' and len(batch['scheduled']) == 1:
            continue
        for logical, physical, mapping, rows, *_ in batch['reads']:
            key = logical,physical,mapping
            compact = batch['compacted'] and logical >= dispatch['replay']['start']
            sizes = batch['retained'] if compact else batch['scheduled']
            check(rows == sum(sizes) and all(type(n) is int and n > 0 for n in sizes)
                  and physical in edges and logical in edges and
                  ((mapping == 'direct' and physical == logical) or
                   (mapping == 'replay_cursor' and compact and
                    physical == logical-dispatch['replay']['start'])), 'GATE_MAP')
            route = f'{logical}/{physical}/{mapping}'
            first = report['first_shared'][route]
            check(first['consumed'] is True and first['dequant_scale'] == 'fp32_swiglu'
                  and first['join'] == edges[physical]['join']
                  and report['physical_reads'][edges[physical]['down']] > 0, 'GATE_JOIN')
            gate = dict(logical=logical, physical=physical, mapping=mapping,
                        width=dispatch['geometry']['hidden'], down=edges[physical]['down'])
            expected.setdefault(key, dict(step=step, shared_gate=gate, members=len(sizes),
                                consumers=[edges[physical]['gate']], rows=[rows],
                                sampled=list(accumulate(sizes, initial=0))[:-1],
                                elements=len(sizes)*gate['width']))
    return gates, expected


def validate(report, paths, generation, mode, *, detail=False, gate_dispatch=None, gain_replay=False):
    from dcatpfi_tools.service_projection_measurement import ROUNDING, GATE_GAIN, schema
    check(not gain_replay or (gate_dispatch is not None and not detail and mode == 'requant'), 'GAIN_SCOPE')
    data = report['numeric_sample']
    check(data['schema'] == (GATE_GAIN if gain_replay else ROUNDING if detail else schema(mode)) and data['mode'] == mode and data['generation'] == generation
          and data['measurement_only'] is True and data['qualification_granted'] is False
          and data['error'] is None and data['pending'] == 0 and not report['open_step'], 'SCOPE')
    events = report['events']
    gate = gate_dispatch is not None
    if gate:
        check(not detail, 'GATE_PROFILE')
        paths, expected = gate_samples(report, gate_dispatch, mode, paths)
    else:
        check(events['closed_producers'] == events['producers']
              and events['readers'] == events['declared_reads'], 'UNCLOSED')
    seen = set()
    covered = set()
    for item in data['samples']:
        readers = tuple(item['consumers'])
        positions = item['sampled']
        key = readers
        check('routed' not in item and ('shared_gate' in item) is gate, 'GATE_PROTOCOL')
        if gate:
            link = item['shared_gate']
            key = link['logical'],link['physical'],link['mapping']
            check(key in expected and all(item[k] == v for k,v in expected[key].items()),
                  'GATE_PACKET')
        check(key not in seen and len(set(readers)) == len(readers) == len(item['rows']) > 0
              and all(p in paths and report['physical_reads'][p] > 0 for p in readers), 'READERS')
        seen.add(key)
        covered.update(readers)
        check(1 <= item['step'] <= events['steps'] and 1 <= len(positions) <= item['members'] <= 8
              and sorted(set(positions)) == positions and 0 <= positions[0]
              and positions[-1] < min(item['rows']), 'ACTIVE_PREFIX')
        check_packet(item, mode, gain_replay or detail or gate and mode == 'shared_int8')
    if gate:
        check(seen == set(expected), 'GATE_MISSING')
    return dict(samples=data['samples'], unobserved=sorted(set(paths)-covered))

def check_fixed(item, mode):
    from fault_injection.b3.service_catalogue import CONTRACTS
    from dcatpfi_tools.service_projection_measurement import FIXED_MODES
    check(('fixed' in item) is (mode in FIXED_MODES), 'FIXED_SCOPE')
    if mode not in FIXED_MODES:
        return
    detail = item['fixed']
    spec, = (c for c in CONTRACTS.values() if c.mode == mode)
    n = item['elements']
    changed = item['code_changes']
    mismatch = item['cpu_code_difference']
    base = {'gain', 'nearest_matches', 'changed_outside_nearest'}
    extra = ({'gain_changes', 'gain_interior'} if mode == 'requant' else
             {'interior', 'down_one', 'negative_floor_not_trunc', 'toward_positive',
              'held_outside_nearest'})
    check(set(detail) == base | extra and type(detail['gain']) is type(spec.gain)
          and detail['gain'] == spec.gain and item['device_scale_equal'] is True
          and type(item['scale_changes']) is int and item['scale_changes'] == 0
          and all(type(detail[k]) is int and 0 <= detail[k] <= n for k in (base | extra)-{'gain'}),
          'FIXED_RECEIPT')
    match = detail['nearest_matches']
    outside = detail['changed_outside_nearest']
    check(outside <= min(changed, n-match) and changed-outside <= match, 'FIXED_MATCHES')
    if mode == 'requant':
        check(0 <= detail['gain_interior'] <= detail['gain_changes'] <= changed-outside
              and changed-outside-detail['gain_changes'] <= mismatch
              and detail['gain_changes'] + mismatch <= n
              and detail['gain_interior'] + item['new_endpoint'] <= changed, 'GAIN_PARTITION')
    else:
        check(detail['held_outside_nearest'] + outside == n-match and outside <= mismatch
              and detail['negative_floor_not_trunc'] <= detail['down_one']
              and detail['down_one']+detail['toward_positive'] <= min(detail['interior'],changed-outside)
              and detail['down_one']+item['new_endpoint'] <= changed
              and detail['toward_positive']+outside <= mismatch
              and detail['interior'] <= match and detail['down_one']+mismatch <= n,
              'FLOOR_PARTITION')


def check_route_fixed(item, mode):
    """W13 only. Check routes separately from arithmetic and never suppress a difference."""
    evidence = item['fixed_replay']
    check(mode in ('requant','floor_fixed') and 'routed' in item and 'shared_gate' not in item
          and set(evidence) == {'packed_rows','compared','coordinates'}, 'W13_DOMAIN')
    lengths = evidence['packed_rows']
    check(len(lengths) == len(item['sampled']) and
          all(type(n) is int and 0 < n <= 2048 for n in lengths), 'W13_LENGTH')
    d = evidence['compared']
    mismatch = item['cpu_code_difference']
    coords = evidence['coordinates']
    check(type(coords) is list and len(coords)==min(8,mismatch)
          and all(type(v) is list and len(v)==2 and type(v[0]) is type(v[1]) is int
                  and v[0] in item['routed']['members'] and 0 <= v[1] < item['routed']['width']
                  for v in coords)
          and all(a < b for a,b in zip(coords,coords[1:])), 'W13_COORDINATES')
    if not mismatch:
        check(d == {}, 'W13_UNNEEDED')
        return
    classified = {'division','guard','rounding','conversion','mixed','unresolved'}
    ties = {'reference_tie', 'device_tie', 'guard_changed'}
    check(set(d) == classified | ties | {'replay_code_delta','quotient_changed'}
          and all(type(v) is int and 0 <= v <= item['elements'] for v in d.values())
          and all(d[k] <= mismatch for k in ties)
          and sum(d[k] for k in classified) == mismatch
          and d['division'] <= d['quotient_changed']
          and d['unresolved'] <= d['replay_code_delta']
          and (mode == 'floor_fixed' or d['guard_changed'] == d['guard'] == 0),
          'W13_REPLAY_COUNTS')


def check_packet(item, mode, replay):
    positions = item['sampled']
    n = item['elements']
    check(type(n) is int and n > 0 and n % len(positions) == 0, 'SHAPE')
    check(all(type(item[k]) is int and 0 <= item[k] <= n for k in
              ('code_changes','new_zero','new_endpoint','new_clipped','cpu_code_difference'))
          and item['new_clipped'] <= item['new_endpoint'] <= item['code_changes']
          and item['new_zero'] <= item['code_changes']
          and 0 <= item['scale_changes'] <= len(positions)
          and type(item['device_scale_equal']) is bool
          and all(math.isfinite(item[k]) and item[k] >= 0 for k in ('mae_before','mae_used')),
          'COUNTS')
    check_fixed(item, mode)
    check(('rounding' in item) is replay, 'ROUNDING_SCOPE')
    if replay:
        check(mode == 'shared_int8' or mode == 'requant' and 'shared_gate' in item and 'routed' not in item,
              'ROUNDING_MODE')
        check_rounding(item)
    if mode == 'shared_int8':
        check(item['members'] > 1 and 0 <= item['requests_below_peak'] < item['members'],
              'SHARED_DOMAIN')
    width = n // len(positions)
    check(type(item['merged_pairs']) is int and
          0 <= item['merged_pairs'] <= len(positions) * width * (width - 1) // 2, 'PAIRS')
