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


def validate(report, paths, generation, mode):
    from dcatpfi_tools.service_projection_measurement import PROFILE
    data = report['numeric_sample']
    check(data['schema'] == PROFILE and data['mode'] == mode and data['generation'] == generation
          and data['measurement_only'] is True and data['qualification_granted'] is False
          and data['error'] is None and data['pending'] == 0 and not report['open_step'], 'SCOPE')
    events = report['events']
    check(events['closed_producers'] == events['producers']
          and events['readers'] == events['declared_reads'], 'UNCLOSED')
    seen = set()
    covered = set()
    for item in data['samples']:
        readers = tuple(item['consumers'])
        positions = item['sampled']
        check(readers not in seen and len(set(readers)) == len(readers) == len(item['rows']) > 0
              and all(p in paths and report['physical_reads'][p] > 0 for p in readers), 'READERS')
        seen.add(readers)
        covered.update(readers)
        check(1 <= item['step'] <= events['steps'] and 1 <= len(positions) <= item['members'] <= 8
              and sorted(set(positions)) == positions and 0 <= positions[0]
              and positions[-1] < min(item['rows']), 'ACTIVE_PREFIX')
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
        if mode == 'shared_int8':
            check(item['members'] > 1 and 0 <= item['requests_below_peak'] < item['members'],
                  'SHARED_DOMAIN')
        width = n // len(positions)
        check(type(item['merged_pairs']) is int and
              0 <= item['merged_pairs'] <= len(positions) * width * (width - 1) // 2, 'PAIRS')
    return dict(samples=data['samples'], unobserved=sorted(set(paths)-covered))
