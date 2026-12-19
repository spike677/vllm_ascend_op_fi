"""Read reviewed isolated producer samples. No mechanism or release promotion."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from .projection_numeric import check


def counts(samples):
    """Count producer packets per worker, never expand a packet by reader count."""
    if not samples:
        return None
    n = sum(p['elements'] for p in samples)
    check(n > 0, 'EMPTY_PACKET')
    metrics = {k: sum(p[k] for p in samples) for k in (
        'elements', 'code_changes', 'scale_changes', 'new_endpoint', 'new_clipped',
        'new_zero', 'merged_pairs', 'cpu_code_difference')}
    for key in ('mae_before', 'mae_used'):
        metrics[key] = math.fsum(p[key] * p['elements'] for p in samples) / n
    metrics.update(
        worker_packets=len(samples),
        sampled_positions=sum(len(p['sampled']) for p in samples),
        reader_edges=sum(len(p['consumers']) for p in samples),
        packets_by_reader_count=dict(sorted(Counter(str(len(p['consumers'])) for p in samples).items())),
        changed_code_packets=sum(p['code_changes'] > 0 for p in samples),
        members=dict(sorted(Counter(str(p['members']) for p in samples).items())),
        prefix_only_packets=sum(len(p['sampled']) < p['members'] for p in samples),
        scale_reference_mismatch_packets=sum(not p['device_scale_equal'] for p in samples),
        code_reference_mismatch_packets=sum(p['cpu_code_difference'] != 0 for p in samples),
        packets_with_clipping=sum(p['new_clipped'] > 0 for p in samples),
        packets_with_new_merges=sum(p['merged_pairs'] > 0 for p in samples),
    )
    if any('fixed' in p for p in samples):
        check(all('fixed' in p for p in samples), 'MIXED_FIXED_SCOPE')
        evidence = [p['fixed'] for p in samples]
        keys = set(evidence[0])
        gain = evidence[0]['gain']
        check(all(set(v) == keys and type(v['gain']) is type(gain)
                  and v['gain'] == gain for v in evidence), 'MIXED_FIXED_RULE')
        metrics['fixed'] = dict(gain=gain, **{k: sum(v[k] for v in evidence)
                                             for k in sorted(keys-{'gain'})})
    if any('requests_below_peak' in p for p in samples):
        check(all('requests_below_peak' in p for p in samples), 'MIXED_PEAK_DOMAIN')
        metrics['packets_with_lower_peak_request'] = sum(
            p['requests_below_peak'] > 0 for p in samples)
    if any('rounding' in p for p in samples):
        check(all('rounding' in p for p in samples), 'MIXED_REPLAY_SCOPE')
        from .projection_numeric import check_rounding
        for item in samples:
            check_rounding(item)
        detail = [p['rounding'] for p in samples]
        names = ('reproduced_division','reproduced_round','reproduced_cast','mixed_stage',
                 'unresolved','device_ties','reference_ties','differing_at_reference_tie',
                 'differing_at_device_tie','device_round_delta_at_tie','device_round_code_delta',
                 'cast_code_delta','quotient_fp32_delta','quotient_code_delta','replay_code_delta')
        metrics['arithmetic_replay'] = {
            **{k: sum(p[k] for p in detail) for k in names},
            'largest_quotient_delta': max(p['max_abs_quotient_delta'] for p in detail),
            'largest_half_distance': max((p['max_half_distance'] for p in detail
                                         if p['max_half_distance'] is not None), default=None),
        }
    checked = [p['fixed_replay'] for p in samples if 'fixed_replay' in p]
    if checked:
        check(len(checked) == len(samples), 'MIXED_W13_REPLAY')
        combined = Counter()
        for rec in checked:
            combined.update(rec['compared'])
        metrics['fixed_replay'] = dict(packets_with_replay=sum(bool(rec['compared']) for rec in checked),
                                        counts=dict(combined))
    return metrics


def aggregate(report):
    """Input is the output of qsa_producer_review, not a raw query snapshot."""
    from dcatpfi_tools.service_projection_measurement import FIXED_MODES, MODES
    check(report['measurement_only'] is True and report['qualification_granted'] is False
          and report['dual_pass'] == [] and report['partial_scope'] is True, 'ISOLATED')
    cycles = report['cycles']
    gate = report.get('protocol') == 'v41-batched-shared'
    routed = report.get('protocol') in ('v41-batched-routed', 'q4-ep-stack')
    detail = report.get('division_replay', False)
    check(type(detail) is bool and (not detail or report['protocol'] == 'v41-batched-queries'),
          'REPLAY_PROTOCOL')
    fixed = report.get('fixed_scale', False)
    check(type(fixed) is bool and not (fixed and detail), 'FIXED_PROFILE')
    route_check = report.get('route_fixed_replay', False)
    check(type(route_check) is bool and (not route_check or report['protocol']=='q4-ep-stack' and fixed),
          'W13_PROFILE')
    gain_replay = report.get('gate_gain_replay', False)
    check(type(gain_replay) is bool and (not gain_replay or gate and fixed and not detail), 'GAIN_PROFILE')
    modes = ('requant',) if gain_replay else FIXED_MODES if fixed else ('shared_int8',) if detail else MODES
    check([c['producer_mode'] for c in cycles] == list(modes)
          and len({c['public'] for c in cycles}) == len(cycles), 'MODES')
    out = []
    for cycle in cycles:
        workers = cycle['numeric']
        check(cycle['program'] == 'dcat' and cycle['qualification_granted'] is False
              and cycle['states_restored'] is True and [w['rank'] for w in workers] == [0, 1],
              'WORKERS')
        if gate:
            check(cycle['affected'] == ['gate'] and cycle['unavailable'] == ['down']
                  and cycle['binding_coverage'] % 2 == 0, 'GATE_TARGET')
        if routed:
            check(cycle['affected'] == ['w13'] and cycle['unavailable'] == ['w2'], 'ROUTED_TARGET')
        targets = cycle['binding_coverage'] // 2 if gate else cycle['binding_coverage']
        worker_counts, packets = [], []
        for worker in workers:
            samples = worker['samples']
            replay = gain_replay or detail or (gate or routed) and cycle['producer_mode'] == 'shared_int8'
            check(all(('rounding' in p) is replay and ('shared_gate' in p) is gate and ('routed' in p) is routed
                      for p in samples), 'ROUNDING_COVERAGE')
            check(all(('fixed' in p) is fixed and ('fixed_replay' in p) is route_check
                      for p in samples), 'FIXED_COVERAGE')
            if fixed:
                from .projection_numeric import check_packet
                for p in samples:
                    check_packet(p, cycle['producer_mode'], gain_replay)
                    if route_check:
                        from .projection_numeric import check_route_fixed
                        check_route_fixed(p, cycle['producer_mode'])
            routes = [tuple(p['consumers']) for p in samples]
            readers = set().union(*routes)
            missing = worker['unobserved']
            if gate:
                routes = [(p['shared_gate']['logical'], p['shared_gate']['physical'],
                           p['shared_gate']['mapping']) for p in samples]
            if routed:
                routes = [(p['routed']['logical'],p['routed']['physical'],p['routed']['mapping'],
                           p['routed']['engine']) for p in samples]
            check(len(set(routes)) == len(routes) and not readers.intersection(missing)
                  and len(readers) + len(set(missing)) == targets, 'COVERAGE')
            worker_counts.append(dict(rank=worker['rank'], sampled_paths=len(readers),
                                      unobserved=missing, totals=counts(samples)))
            packets.extend(samples)
        out.append(dict(public=cycle['public'], version=cycle['version'],
                        mode=cycle['producer_mode'], generation=cycle['generation'],
                        selected_paths_per_worker=targets,
                        **({'linked_downstream_paths_per_worker':targets} if gate or routed else {}),
                        full_run_reads=cycle['readers'], full_run_hits=cycle['hits'],
                        states_restored=cycle['states_restored'],
                        restored_equal=cycle['restored_equal'], changed=cycle['changed'],
                        sampled=counts(packets), workers=worker_counts))
    return dict(schema='projection-worker-samples-v1', protocol=report['protocol'],
                selected=report['scope'], wheel=report['wheel'], run=report['run'],
                installed=report['implementation'], archive=report['archive'],
                measurement_only=True, qualification_granted=False,
                unit=('one observation per worker, generation, source engine and W13 route' if routed else
                      'one observation per worker, generation, logical layer and physical gate route'
                      if gate else 'one observation per worker, generation and ordered consumer tuple'),
                sample=('first local row and lowest destination slot per available source request'
                        if routed else 'first valid row of each request visible to every reader'),
                collisions='pairs of elements with different old codes in a single sampled row',
                **({'division_replay': True} if detail else {}),
                **({'gate_gain_replay': True} if gain_replay else {}),
                **({'route_fixed_replay': True} if route_check else {}),
                **({'fixed_scale': True} if fixed else {}), cycles=out)


def replay(job, reviewed):
    """Recompute from the archived originals and reject a stale edited review."""
    from .qsa_producer_review import review
    raw = Path(reviewed).read_bytes()
    actual = review(Path(job))
    check(json.loads(raw) == json.loads(json.dumps(actual)), 'REVIEW_MISMATCH')
    return dict(**aggregate(actual), review_sha256=sha256(raw).hexdigest(),
                reporter_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('reviewed', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.job, args.reviewed), ensure_ascii=False, allow_nan=False, indent=2))
