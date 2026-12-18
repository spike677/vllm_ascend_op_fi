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
    if any('requests_below_peak' in p for p in samples):
        check(all('requests_below_peak' in p for p in samples), 'MIXED_PEAK_DOMAIN')
        metrics['packets_with_lower_peak_request'] = sum(
            p['requests_below_peak'] > 0 for p in samples)
    return metrics


def aggregate(report):
    """Input is the output of qsa_producer_review, not a raw query snapshot."""
    from dcatpfi_tools.service_projection_measurement import MODES
    check(report['measurement_only'] is True and report['qualification_granted'] is False
          and report['dual_pass'] == [] and report['partial_scope'] is True, 'ISOLATED')
    cycles = report['cycles']
    check([c['producer_mode'] for c in cycles] == list(MODES)
          and len({c['public'] for c in cycles}) == len(cycles), 'MODES')
    out = []
    for cycle in cycles:
        workers = cycle['numeric']
        check(cycle['program'] == 'dcat' and cycle['qualification_granted'] is False
              and cycle['states_restored'] is True and [w['rank'] for w in workers] == [0, 1],
              'WORKERS')
        worker_counts, packets = [], []
        for worker in workers:
            samples = worker['samples']
            routes = [tuple(p['consumers']) for p in samples]
            readers = set().union(*routes)
            missing = worker['unobserved']
            check(len(set(routes)) == len(routes) and not readers.intersection(missing)
                  and len(readers) + len(set(missing)) == cycle['binding_coverage'], 'COVERAGE')
            worker_counts.append(dict(rank=worker['rank'], sampled_paths=len(readers),
                                      unobserved=missing, totals=counts(samples)))
            packets.extend(samples)
        out.append(dict(public=cycle['public'], version=cycle['version'],
                        mode=cycle['producer_mode'], generation=cycle['generation'],
                        selected_paths_per_worker=cycle['binding_coverage'],
                        full_run_reads=cycle['readers'], full_run_hits=cycle['hits'],
                        states_restored=cycle['states_restored'],
                        restored_equal=cycle['restored_equal'], changed=cycle['changed'],
                        sampled=counts(packets), workers=worker_counts))
    return dict(schema='projection-worker-samples-v1', protocol=report['protocol'],
                selected=report['scope'], wheel=report['wheel'], run=report['run'],
                installed=report['implementation'], archive=report['archive'],
                measurement_only=True, qualification_granted=False,
                unit='one observation per worker, generation and ordered consumer tuple',
                sample='first valid row of each request visible to every reader',
                collisions='pairs of elements with different old codes in a single sampled row',
                cycles=out)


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
