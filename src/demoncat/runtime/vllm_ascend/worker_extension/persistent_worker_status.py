"""Correlate actual all-rank step recovery; never manufacture canary evidence."""
from copy import deepcopy
from .serving_context import require


def settlement(rows, members):
    expected = {m['rank']: m for m in members}
    require(len(rows) == len(expected) and len(expected) == len(members), 'PERSISTENT_STEP_STATUS_RANKS_REQUIRED')
    states = {}
    for row in rows:
        member = row.get('worker', {})
        rank = member.get('rank')
        require(rank in expected and member == expected[rank] and rank not in states,
                'PERSISTENT_STEP_STATUS_WORKER_CHANGED')
        state = row.get('response', {}).get('provider_state', {})
        require(type(state.get('worker_boundary')) is dict, 'PERSISTENT_STEP_STATUS_PROOF_MISSING')
        states[rank] = state
    guards = [s['worker_boundary'] for s in states.values()]
    if (any(g.get('stopped') for g in guards) and not all(g.get('stopped') for g in guards)
            and not any(g.get('recovery_required') for g in guards)):
        # Host queries are sequential RPCs and may straddle the common Worker
        # recovery boundary. This is not a restoration proof or a C failure.
        return dict(item_status='RECOVERY_STATUS_PENDING',classification='PENDING',
                    recovery_required=None,measurement_required_for_registration=True)
    if not any(g.get('stopped') for g in guards):
        require(not any(g.get('recovery_required') for g in guards), 'PERSISTENT_STEP_INCONSISTENT_STATUS')
        return None
    complete = all(g.get('stopped') is True and g.get('recovery_required') is False for g in guards)
    for state in states.values():
        recovery = state['worker_boundary'].get('recovery') or {}
        proof = recovery.get('ranks', [])
        complete = complete and recovery.get('group_restored') is True
        complete = complete and len(proof) == len(expected) and all(type(p) is dict for p in proof)
        if not complete: break
        complete = (sorted(p.get('rank', -1) for p in proof) == sorted(expected)
            and all((p.get('owner'), p.get('generation')) == (states[p['rank']].get('owner'), states[p['rank']].get('generation'))
                    and p.get('reason') is None and all(p.get('proof', {}).get(k) is True
                        for k in ('drained', 'bytes_restored', 'resources_zero')) for p in proof)
            and state.get('enabled') is False and state.get('registered') is False
            and all(state.get(k) == 0 for k in ('leases', 'owned_hooks', 'inflight')))
    failed = any(g.get('failure') for g in guards)
    return dict(item_status='FAILED' if failed or not complete else 'STOPPED',
        classification=('B' if failed else 'STOPPED') if complete else 'C',
        recovery_required=not complete,
        affected_request_ids=sorted({rid for g in guards for rid in g.get('affected_request_ids', [])}),
        ranks=[dict(rank=rank, **deepcopy(state['worker_boundary'])) for rank, state in sorted(states.items())],
        measurement_required_for_registration=True)
