"""All-rank failure settlement using the existing persistent recovery protocol.

The host never repairs tensors here. Provider identities are pinned while the
lease is healthy. A failed item remains FAILED even after successful recovery.
"""
from copy import deepcopy
from fault_injection.failure_boundary import BoundaryState, settle_group


def settle_measured(states, recover, *, expected_identities):
    """Same standard recovery; daily core proof is not measured qualification."""
    identities={s.rank:(s.owner,s.generation) for s in states}
    if (not states or sorted(s.rank for s in states)!=list(range(len(states)))
            or identities!=expected_identities):
        raise ValueError('FAILURE_GROUP_OWNER_GENERATION_MISMATCH')
    unsafe=any(s.classification=='C' for s in states)
    unwritten=all(s.writes_accounted and not s.writes for s in states)
    try:
        proofs=recover([s.snapshot() for s in states])
        complete=(type(proofs)is list and len(proofs)==len(states)
            and sorted(p.get('rank',-1) for p in proofs)==list(range(len(states)))
            and all((p.get('owner'),p.get('generation'))==identities[p['rank']]
                and all(p.get(k)is True for k in ('drained','bytes_restored','resources_zero'))
                for p in proofs))
    except Exception as error:
        complete=False;proofs=[dict(recovery_error=repr(error))]
    classification='C' if unsafe or not complete else 'A' if unwritten else 'B'
    for state in states:
        state.classification=classification
        state.recovery=dict(proofs=deepcopy(proofs),item_status='FAILED',
            measurement_required_for_registration=True)
    return [s.snapshot() for s in states]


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
        # proven regions and releases leases. AUTO also runs its canary;
        # MEASURED requires separate effect evidence for registration.
        client.disable()
        proof = client.recovery
        return [dict(rank=s.rank, owner=s.owner, generation=s.generation,
                     drained=True, bytes_restored=proof.get('bytes_restored'),
                     resources_zero=proof.get('resources_zero'),
                     canary_exact=proof.get('canary_exact')) for s in states]

    client._settling_model_failure = True
    try:
        from .recovery_policy import MEASURED
        classify=settle_measured if client.recovery_protocol==MEASURED else settle_group
        result = classify(states, recover,
                              expected_identities=client._failure_identities)
        unsafe = any(r['classification'] == 'C' for r in result)
        if not unsafe:
            client.detach()
        # C keeps the existing paused ingress and ownership. Only a successful
        # standard recovery releases ingress; no flag can claim byte recovery.
        client.model_failure = dict(item_status='FAILED', ranks=result,
                                    recovery_required=unsafe)
        request_id=getattr(client,'_current_response_request_id',None)
        if request_id:
            client.model_failure['affected_request_ids']=[request_id]
            client.model_failure['request_identity_source']='HOST_SERIAL_HTTP_RESPONSE'
        return result
    finally:
        client._settling_model_failure = False
