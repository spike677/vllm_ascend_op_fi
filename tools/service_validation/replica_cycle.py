"""Replay a coordinator trace using the installed per-engine evidence gates.

All sequence numbers refer to a single ordered coordinator event stream. They
are not timestamps from different machines. This module never issues commands.
"""
from dcatpfi_tools.service_transition_evidence import ReplicaReceipts
from dcatpfi_tools.service_replica_checks import NativeReceipts


def require(ok, error):
    if not ok:
        raise ValueError(error)


def zero(row, *keys):
    return all(type(row.get(k)) is int and row[k]==0 for k in keys)


def cycle(ctx, census, engine_boots, trace, *, outcome, client=None):
    """Review a complete transaction. Incomplete/uncertain histories fail closed."""
    require(outcome=='applied' or ctx.action=='enable' and outcome in ('no_write','rolled_back'),
            'OUTCOME')
    stages = ('reserve','drained',outcome,'release_ready','resume','verified','reopen')
    require(set(trace)=={'ingress',*stages},'PHASE_SET')
    if client is None:
        receipts = ReplicaReceipts(ctx, census, engine_boots, trace['ingress'])
    else:
        receipts = NativeReceipts(ctx, census, engine_boots, trace['ingress'], client)
    for phase in stages:
        if client is not None and phase in ('drained', 'resume'):
            receipts.accept(phase, trace[phase], broadcast=client.get(phase))
        else:
            receipts.accept(phase, trace[phase])
    return dict(action=ctx.action,outcome=outcome,engines=2,workers=len(ctx.ranks),apis=len(census['apis']),
                resume_allowed=False,qualification_granted=False,offline=True)


def _visual_layers(ctx, census, trace, outcome, model, name):
    """Renderer eviction is local. One encoder operation per engine is global."""
    ingress = trace['ingress']
    require(census['profile'] == model, 'VISUAL_DEPLOYMENT')
    endpoints = {r['api']: r for r in ingress['receipts']}
    # The two renderers and two receivers can have different dependencies.
    # A cache left intact needs a positive witness of independent inputs.
    source = trace['reopen'].get('renderer')
    require(isinstance(source, list) and len(source) == len(endpoints), 'RENDERER_COUNT')
    done = max(e['reply'] for e in trace[outcome])
    ready = min(e['send'] for e in trace['release_ready'])
    acks = set()
    cleared = []
    for event in source:
        i = event.get('api')
        ack = event.get('ack')
        require(type(i) is int and i in endpoints and event.get('model') == model
                and event.get('name') == name and event.get('stage') == 'renderer'
                and event.get('ok') is True and event.get('held') is True
                and type(ack) is int and done < ack < ready and ack not in acks
                and all(type(event.get(k)) is type(endpoints[i][k]) and event[k] == endpoints[i][k]
                        for k in (*ctx.stamp(), 'port', 'coordinator', 'operation', 'launch',
                                  'boot', 'pid', 'ticket')), 'RENDERER_SCOPE')
        acks.add(ack)
        del endpoints[i]
        require(zero(event, 'pending_readers', 'engine_broadcasts'), 'RENDERER_FANOUT')
        if event.get('affected') is True:
            require(event.get('invalidated') is True and zero(event, 'reusable_entries'),
                    'RENDERER_STALE')
            cleared.append(i)
        else:
            require(event.get('affected') is False and event.get('source_input_unchanged') is True
                    and event.get('no_result_alias') is True, 'RENDERER_SCOPE_UNKNOWN')
    for e in trace[outcome]:
        affected = e.get('receiver_affected')
        require(type(affected) is bool and type(e.get('encoder_resets')) is int
                and e['encoder_resets'] == 1 and type(e.get('mm_resets')) is int
                and e['mm_resets'] == int(affected) and e.get('mm_dependency_checked') is True,
                'GLOBAL_CACHE_CALLS')
        if affected:
            require(e.get('receiver_isolated') is True and zero(e, 'old_receiver_entries'),
                    'RECEIVER_STALE')
        else:
            require(e.get('receiver_input_unchanged') is True and
                    e.get('no_receiver_result_alias') is True, 'RECEIVER_SCOPE_UNKNOWN')
    return sorted(cleared)


def visual_cycle(ctx, census, engine_boots, trace, *, outcome, model, name, client=None):
    """Additionally check both local image caches. Never infer this from a KV reset.

    Encoder snapshots are attached to the same drain and terminal scheduler and worker
    receipts already checked by cycle. No separate cache RPC is performed here.
    """
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    from fault_injection.b3.service_visual_cache import verify_drained, verify_empty

    require(name in PATCH_NAMES and model in ('q4','v41') and outcome in ('applied','rolled_back'),
            'ENCODER_SCOPE')
    result=cycle(ctx,census,engine_boots,trace,outcome=outcome,client=client)
    checked={}
    for phase, verify in (('drained',verify_drained), (outcome,verify_empty)):
        invalidated = phase == outcome
        for e in trace[phase]:
            i=e['engine']
            require(e.get('name')==name and e.get('model')==model
                    and e.get('encoder_invalidated') is invalidated
                    and e.get('external_encoder') is False,'ENCODER_UNPROVEN')
            # Each scheduler owns its own pool, even when the other DP engine was idle.
            s=e.get('encoder')
            require(isinstance(s,dict) and isinstance(s.get('counts'),dict)
                    and all(type(s.get(key)) is int for key in ('capacity','free','freeable')),
                    'ENCODER_SCHEDULER')
            members=census['tp'][i]
            rows={w['rank']:w for w in e['workers']}
            for w in rows.values():
                encoder=w.get('encoder')
                require(w.get('name')==name and isinstance(encoder,dict)
                        and isinstance(encoder.get('caches'),dict),'ENCODER_WORKER')
            verify(s,[rows[r] for r in members],members,model)
            checked[i]=len(members)
    cleared = (_visual_layers(ctx, census, trace, outcome, model, name)
               if result['apis'] == 2 else [])
    return dict(result,encoder_workers=checked,model=model,name=name,
                renderer_invalidations=cleared,processor_reset_proven=len(cleared)==result['apis'],
                device_execution_proven=False)
