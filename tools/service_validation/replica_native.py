"""Audit DP2 client fan-out and lifetime evidence. No control or device calls."""
from replica_cycle import cycle, require, visual_cycle, zero


def _wire(profile, events):
    """Check a complete ordered scheduler trace, including any read-only probes."""
    pause = {'q4': 'pause_generation', 'v41': 'pause_scheduler'}.get(profile)
    require(pause and type(events) is list, 'WIRE_SCOPE')
    pending = {0, 1}
    stage = 'pause'
    seen = dict(paused=set(), released=set())
    for item in events:
        require(type(item) is list and len(item) == 3, 'WIRE_EVENT')
        op, engine, args = item
        require(type(engine) is int and engine in (0, 1) and type(args) is list, 'WIRE_TARGET')
        if op == 'is_scheduler_paused':
            require(not args and stage in seen, 'CONSENSUS_ORDER')
            seen[stage].add(engine)
        elif op == pause:
            require(stage == 'pause' and engine in pending and len(args) == 2
                    and args[0] == 'wait' and args[1] is False, 'PAUSE_DELIVERY')
            pending.remove(engine)
            if not pending:
                pending = {0, 1}
                stage = 'paused'
        elif op == 'resume_scheduler':
            require(stage in ('paused', 'resume') and seen['paused'] == {0, 1}
                    and not args and engine in pending, 'RESUME_DELIVERY')
            pending.remove(engine)
            stage = 'resume' if pending else 'released'
        else:
            raise ValueError('UNREVIEWED_SCHEDULER_CALL')
    require(stage == 'released' and seen['released'] == {0, 1}, 'INCOMPLETE_FANOUT')


def archive_fanout(profile, stack):
    """Replay the read-only transport experiment separately from a service switch."""
    queue = stack['waiting_paused']
    require(queue['counts'] == [0, 1] and queue['has_work'] is False, 'WAITING_REPRO')
    require(stack['plain_rpc'] == [dict(engine=0, ok=True)] and
            stack['per_engine_rpc'] == [[dict(engine=0, ok=True)], [dict(engine=1, ok=False)]],
            'SECOND_ENGINE_REPRO')
    require('[True, False]' in stack['paused_disagreement'] and
            stack['synthetic_prefix_second_false'] is False and stack['encoder_method_return'] is None,
            'CONSENSUS_REPRO')
    # These two test RPCs deliberately compare different *read* APIs in the fixture.
    # A real activation cannot be replayed to fetch another engine's reply.
    probes = {'collective_rpc': ['test_fixture', None], 'reset_prefix_cache': [False, False],
              'reset_encoder_cache': []}
    counts = {op: [0, 0] for op in probes}
    calls = []
    for op, engine, args in stack['trace']:
        if op in probes:
            require(type(engine) is int and engine in (0, 1) and args == probes[op], 'PROBE')
            counts[op][engine] += 1
        else:
            calls.append([op, engine, args])
    require(counts == {'collective_rpc': [2, 2], 'reset_prefix_cache': [1, 1],
                       'reset_encoder_cache': [1, 1]}, 'PROBE_COUNT')
    _wire(profile, calls)
    return dict(image=stack['image'], archive=stack['archive'], pause=calls[0][0],
                resume='resume_scheduler', per_engine=[1, 1], ordinary_rpc_omits_rejection=True,
                waiting_despite_idle=queue['counts'][1], consensus_detects_disagreement=True,
                exclusive_owner_proven=False, scope='archived CPU methods only')


def _entrances(census, ingress):
    """A handler can finish while a detached request or cancellation is still live."""
    routes = census.get('routes')
    require(type(routes) is dict and set(routes) == {0, 1}
            and all(type(i) is int for i in routes), 'ROUTE_INVENTORY')
    sealed = set()
    for api in ingress['receipts']:
        at = api.get('sealed_at')
        require(type(at) is int and at >= 0 and at not in sealed, 'ADMISSION_SEQUENCE')
        sealed.add(at)
        inventory = routes[api['api']]
        require(type(inventory) is dict and set(inventory) == {'websocket', 'background'}
                and all(type(value) is bool for value in inventory.values())
                and api.get('routes_checked') is True, 'ROUTE_INVENTORY')
        jobs = api.get('jobs')
        require(type(jobs) is dict and set(jobs) == set(inventory), 'JOB_COVERAGE')
        for kind, enabled in inventory.items():
            job = jobs[kind]
            require(type(job) is dict and job.get('enabled') is enabled
                    and zero(job, 'active', 'awaiting_abort', 'pending_delivery'), 'LIVE_JOB')
            if enabled:
                require(job.get('admission_held') is True and job.get('registration_complete') is True
                        and job.get('engine_finished') is True, 'UNTRACKED_JOB')
    require(max(sealed) < min(r['ack'] for r in ingress['receipts']), 'DRAIN_BEFORE_SEAL')


def _dp_completion(trace, client, stage):
    """Require both participants to finish the same control synchronization.

    The pause vote can iterate. Check its last successful round, after drain.
    The resume MAX runs *after* local state may already say unpaused.
    """
    pausing = stage == 'drained'
    prepare = 'reserve' if pausing else 'release_ready'
    completed = trace[stage]
    ready = {e['engine']: e for e in trace[prepare]}
    group = client.get('dp_engines')
    require(type(group) is tuple and all(type(i) is int for i in group)
            and len(group) == 2 and set(group) == {0, 1}, 'DP_ENGINE_GROUP')
    syncs = set()
    for event in completed:
        before = ready[event['engine']]
        require(zero(before, 'collectives') and before.get('pending_operation') is False
                and before.get('transition_ready') is True, 'DP_NOT_PREPARED')
        # This is a normalized completion receipt, not an is_paused snapshot.
        sync = event.get('control_sync')
        require(type(sync) is dict and sync.get('completed') is True
                and sync.get('group') == group and all(type(i) is int for i in sync['group'])
                and sync.get('operation') == event['operation']
                and sync.get('broadcast_id') == event['broadcast_id']
                and sync.get('boot') == event['boot'] and sync.get('ticket') == event['ticket']
                and sync.get('scope') == 'dp_cpu' and sync.get('status') == 'ok'
                and type(sync.get('round')) is int and sync['round'] >= 0, 'DP_COMPLETION')
        syncs.add(sync['round'])
        if pausing:
            require(sync.get('op') == 'SUM' and type(sync.get('votes')) is int
                    and sync['votes'] == len(group) and zero(sync, 'unfinished'), 'PAUSE_VOTE')
        else:
            require(sync.get('op') == 'MAX' and zero(sync, 'unfinished')
                    and sync.get('release_confirmed') is True, 'RESUME_MAX')
    require(len(syncs) == 1, 'DP_ROUND')


def review_native_cycle(ctx, census, boots, trace, *, outcome, client, visual_name=None):
    """Additional evidence for a single DPLB client, never permission to resume."""
    require(census.get('apis') == [0, 1], 'DUAL_API_ONLY')
    profile = census['profile']
    if visual_name is None:
        require(not any('encoder' in e for e in trace[outcome]), 'VISUAL_REVIEW_REQUIRED')
        report = cycle(ctx, census, boots, trace, outcome=outcome)
    else:
        report = visual_cycle(ctx, census, boots, trace, outcome=outcome, model=profile, name=visual_name)
    ingress = trace['ingress']
    _entrances(census, ingress)
    for event in trace['reserve']:
        require(event.get('has_work') is False and zero(
            event, 'requests', 'running', 'waiting', 'streaming', 'pending_submissions',
            'active_sequences', 'batch_queue', 'async_results', 'cache_readers'), 'PRE_PAUSE_DRAIN')
    require(all(client.get(k) == ingress[k] and type(client[k]) is type(ingress[k])
                for k in ('operation', 'launch', 'coordinator', 'port', *ctx.stamp())),
            'CLIENT_IDENTITY')
    api = client.get('api')
    require(type(api) is int and api in (0, 1) and
            client.get('boot') == census['api_roster'][api]['boot'] and
            client.get('full_trace') is True, 'CLIENT_ROSTER')
    _wire(profile, client.get('wire'))
    # The two per-engine deliveries must belong to a single logical broadcast.
    ids = set()
    for stage, expected in (('drained', True), ('resume', False)):
        call = client.get(stage)
        require(type(call) is dict and type(call.get('id')) is str and call['id']
                and call['id'] not in ids and type(call.get('broadcasts')) is int
                and call['broadcasts'] == 1 and call.get('consensus') is expected, 'BROADCAST')
        ids.add(call['id'])
        for e in trace[stage]:
            require(e.get('broadcast_id') == call['id'] and e.get('pause_observed') is expected
                    and e.get('ticket_checked_in_scheduler') is True, 'CONDITIONAL_TRANSITION')
        _dp_completion(trace, client, stage)
    return dict(report, scheduler_calls=2, device_execution_proven=False)
