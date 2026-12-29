"""Audit DP2 client fan-out and lifetime evidence. No control or device calls."""
from replica_cycle import cycle, require, visual_cycle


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


def review_native_cycle(ctx, census, boots, trace, *, outcome, client, visual_name=None):
    """The scheduler trace checks transport only. Per-stage checks use the installed code."""
    require(census.get('apis') == [0, 1], 'DUAL_API_ONLY')
    profile = census['profile']
    require(type(client) is dict and client.get('full_trace') is True, 'CLIENT_ROSTER')
    _wire(profile, client.get('wire'))
    if visual_name is None:
        require(not any('encoder' in e for e in trace[outcome]), 'VISUAL_REVIEW_REQUIRED')
        report = cycle(ctx, census, boots, trace, outcome=outcome, client=client)
    else:
        report = visual_cycle(ctx, census, boots, trace, outcome=outcome, model=profile,
                              name=visual_name, client=client)
    return dict(report, scheduler_calls=2, device_execution_proven=False)
