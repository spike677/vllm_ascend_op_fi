"""Validate each cache owner while both engine tickets and both API gates are held."""
from .service_transition_evidence import _all_zero, _check as require


def prefix(ctx, events, outcome):
    """A true reset return value alone cannot establish invalidation."""
    changed = outcome in ('applied', 'rolled_back')
    for event in events:
        proof = event.get('prefix_reset')
        if not (changed and ctx.invalidate):
            require(proof is None, 'UNEXPECTED_PREFIX_RESET')
            continue
        require(type(proof) is dict and proof.get('success') is True
                and proof.get('reset_external') is False and proof.get('reset_running_requests') is False
                and type(proof.get('resets')) is int and proof['resets'] == 1
                and _all_zero(proof, ('duplicates', 'aliases', 'live_old_readers', 'reusable_old_blocks')),
                'PREFIX_ALIAS_OR_READER')


def encoder(census, events, name, *, invalidated):
    from fault_injection.b3.service_visual_cache import verify_drained, verify_empty
    model = census['profile']
    verify = verify_empty if invalidated else verify_drained
    checked = {}
    for event in events:
        i = event['engine']
        require(i not in checked and event.get('name') == name and event.get('model') == model
                and event.get('encoder_invalidated') is invalidated
                and event.get('external_encoder') is False, 'ENCODER_UNPROVEN')
        state = event.get('encoder')
        require(type(state) is dict and type(state.get('counts')) is dict
                and all(type(state.get(k)) is int for k in ('capacity', 'free', 'freeable')),
                'ENCODER_SCHEDULER')
        members = census['tp'][i]
        workers = event['workers']
        rows = {w['rank']: w for w in workers}
        require(len(workers) == len(rows) and set(rows) == set(members), 'ENCODER_RANKS')
        for w in rows.values():
            value = w.get('encoder')
            require(w.get('name') == name and type(value) is dict
                    and type(value.get('caches')) is dict, 'ENCODER_WORKER')
        verify(state, [rows[r] for r in members], members, model)
        checked[i] = len(members)
    require(set(checked) == {0, 1}, 'ENCODER_ENGINES')
    return checked


def receivers(events):
    """One global operation per engine, never one broadcast per API."""
    for event in events:
        affected = event.get('receiver_affected')
        require(type(affected) is bool and type(event.get('encoder_resets')) is int
                and event['encoder_resets'] == 1 and type(event.get('mm_resets')) is int
                and event['mm_resets'] == int(affected) and event.get('mm_dependency_checked') is True,
                'GLOBAL_CACHE_CALLS')
        if affected:
            require(event.get('receiver_isolated') is True and _all_zero(event, ('old_receiver_entries',)),
                    'RECEIVER_STALE')
        else:
            require(event.get('receiver_input_unchanged') is True and
                    event.get('no_receiver_result_alias') is True, 'RECEIVER_SCOPE_UNKNOWN')


def renderers(ctx, census, ingress, events, name, *, after):
    """Validate API-local receipts before even preparing the release."""
    endpoints = {r['api']: r for r in ingress['receipts']}
    require(type(events) is list and len(events) == len(endpoints) == 2, 'RENDERER_COUNT')
    acks, cleared = set(), []
    for event in events:
        i, ack = event.get('api'), event.get('ack')
        require(type(i) is int and i in endpoints and event.get('model') == census['profile']
                and event.get('name') == name and event.get('stage') == 'renderer'
                and event.get('ok') is True and event.get('held') is True
                and type(ack) is int and ack > after and ack not in acks
                and all(type(event.get(k)) is type(endpoints[i][k]) and event[k] == endpoints[i][k]
                        for k in (*ctx.stamp(), 'port', 'coordinator', 'operation', 'launch',
                                  'boot', 'pid', 'ticket')), 'RENDERER_SCOPE')
        acks.add(ack)
        del endpoints[i]
        require(_all_zero(event, ('pending_readers', 'engine_broadcasts')), 'RENDERER_FANOUT')
        if event.get('affected') is True:
            require(event.get('invalidated') is True and _all_zero(event, ('reusable_entries',)),
                    'RENDERER_STALE')
            cleared.append(i)
        else:
            require(event.get('affected') is False and event.get('source_input_unchanged') is True
                    and event.get('no_result_alias') is True, 'RENDERER_SCOPE_UNKNOWN')
    return sorted(cleared), max(acks)
