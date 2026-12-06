#!/usr/bin/env python3
"""Check a saved TP2 top-level audit response, without network access."""
import argparse
import json
from pathlib import Path

FIELDS = ('active_hooks', 'kv_leases', 'method_pins', 'snapshots', 'native_regions',
          'hccl_state', 'hccl_buffer_bytes', 'pending')

def check(payload):
    if type(payload.get('exit_code')) is not int or payload['exit_code'] != 0:
        raise ValueError('Audit exit_code is missing or nonzero')
    ranks = payload.get('ranks')
    if not isinstance(ranks, list) or len(ranks) != 2:
        raise ValueError('Expected exactly two rank records')
    seen = set()
    for record in ranks:
        rank = record.get('rank')
        if type(rank) is not int or rank not in (0, 1) or rank in seen or record.get('ok') is not True:
            raise ValueError('Missing, duplicate or failed rank')
        seen.add(rank)
        v = record.get('value', {})
        if v.get('rank') != rank or 'owner' not in v or v['owner'] is not None:
            raise ValueError(f'Rank {rank}: owner or identity is not clean')
        if v.get('recovery_required') is not False:
            raise ValueError(f'Rank {rank}: recovery is unproven')
        for field in FIELDS:
            if type(v.get(field)) is not int or v[field] != 0:
                raise ValueError(f'Rank {rank}: {field} is missing or nonzero')
    return dict(status='PASSED', ranks=sorted(seen), scope='top-level audit; installed dispatchers may remain')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit_json')
    args = p.parse_args()
    try:
        result = check(json.loads(Path(args.audit_json).read_text('utf8')))
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(status='FAILED', reason=str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'PASSED' else 1)
