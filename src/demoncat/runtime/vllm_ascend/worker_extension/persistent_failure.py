"""All-rank failure settlement using the existing persistent recovery protocol.

The host never repairs tensors here. Provider identities are pinned while the
lease is healthy. A failed item remains FAILED even after successful recovery.
"""
from copy import deepcopy
from fault_injection.failure_boundary import BoundaryState, settle_group


def observed_states(rows, members):
    if len(rows) != len(members) or any(r.get('worker') != m for r, m in zip(rows, members)):
        raise ValueError('FAILURE_CONTROL_WORKER_GROUP_CHANGED')
    states = [r.get('response', {}).get('provider_state', {}).get('model_failure') for r in rows]
    if all(s is None for s in states):
        return []
    if any(not isinstance(s, dict) for s in states):
        raise ValueError('FAILURE_CONTROL_ALL_RANK_STATES_REQUIRED')
    for state, member, row in zip(states, members, rows):
        provider = row['response']['provider_state']
        if (state.get('rank') != member['rank'] or state.get('owner') != provider.get('owner')
                or state.get('generation') != provider.get('generation')
                or type(state.get('writes_accounted')) is not bool
                or not isinstance(state.get('writes'), dict)):
            raise ValueError('FAILURE_CONTROL_PROVIDER_IDENTITY_MISMATCH')
    return deepcopy(states)


def settle(client, snapshots):
    """Called under the host lock, never from a model hook or collective."""
    states = []
    for row in snapshots:
        state = BoundaryState(row['owner'], row['generation'], row['rank'],
                              writes_accounted=row['writes_accounted'])
        state.writes = deepcopy(row['writes'])
        state.first_failure = deepcopy(row['failure'])
        state.classification = row['classification']
        states.append(state)

    def recover(unused):
        # disable already pauses ingress, drains/fences all ranks, restores the
        # proven regions, releases leases and runs the fresh-request canary.
        client.disable()
        proof = client.recovery
        return [dict(rank=s.rank, owner=s.owner, generation=s.generation,
                     drained=True, bytes_restored=proof.get('bytes_restored'),
                     resources_zero=proof.get('resources_zero'),
                     canary_exact=proof.get('canary_exact')) for s in states]

    client._settling_model_failure = True
    try:
        result = settle_group(states, recover,
                              expected_identities=client._failure_identities)
        unsafe = any(r['classification'] == 'C' for r in result)
        if not unsafe:
            client.detach()
        # C keeps the existing paused ingress and ownership. Only a successful
        # standard recovery releases ingress; no flag can claim byte recovery.
        client.model_failure = dict(item_status='FAILED', ranks=result,
                                    recovery_required=unsafe)
        return result
    finally:
        client._settling_model_failure = False
