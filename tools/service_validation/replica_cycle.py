"""Replay a coordinator trace using the installed per-engine evidence gates.

All sequence numbers refer to a single ordered coordinator event stream. They
are not timestamps from different machines. This module never issues commands.
"""
from dcatpfi_tools.service_transition_evidence import (
    review_dispatch, review_ingress, review_reopen, review_replicas,
)


def require(ok, error):
    if not ok:
        raise ValueError(error)


def zero(row, *keys):
    return all(type(row.get(k)) is int and row[k]==0 for k in keys)


def cycle(ctx, census, engine_boots, trace, *, outcome):
    """Review a complete transaction. Incomplete/uncertain histories fail closed."""
    require(outcome=='applied' or ctx.action=='enable' and outcome in ('no_write','rolled_back'),
            'OUTCOME')
    dual = census.get('apis') == [0, 1]
    ep=census.get('ep')
    require(type(ep) in (list,tuple) and len(ep)==len(ctx.ranks) and
            all(type(r) is int for r in ep) and set(ep)==set(ctx.ranks),'EP_MEMBERS')
    stamp=ctx.stamp()
    stages=('reserve','drained',outcome,'release_ready','resume','verified')
    require(set(trace)=={'ingress',*stages,'reopen'},'PHASE_SET')
    ingress=trace['ingress']
    barrier = ingress if dual else None
    review_ingress(ctx, census, barrier)
    if not dual:
        require(type(ingress.get('api')) is int and ingress['api']==0 and ingress.get('closed') is True and
                zero(ingress,'accepted','streams','submissions','pending_outputs') and
                all(type(ingress.get(k)) is type(v) and ingress[k]==v for k,v in stamp.items()),
                'INGRESS_DRAIN')
    op=ingress['operation']
    require(type(op) is str and op and type(ingress['sequence']) is int and ingress['sequence']>=0,
            'OPERATION')
    previous=ingress['sequence']
    owners={}
    for phase in stages:
        events=trace[phase]
        require(type(events) is list and len(events)==2 and
                {e['engine'] for e in events}=={0,1},'INCOMPLETE_'+phase)
        sends, replies=[],[]
        for event in events:
            if dual:
                review_dispatch(ctx, event, ingress)
            i=event['engine']
            require(type(i) is int and event.get('ok') is True and
                    event['operation']==op and event['stage']==phase and
                    event['boot']==engine_boots[i] and event['tp']==census['tp'][i] and
                    event['ep']==census['ep'] and
                    all(type(event.get(k)) is type(v) and event[k]==v for k,v in stamp.items()),
                    'STALE_'+phase)
            send,done=event['send'],event['reply']
            require(type(send) is type(done) is int and previous < send < done,'COORDINATOR_ORDER')
            sends.append(send)
            replies.append(done)
            ticket=event['ticket']
            if phase=='reserve':
                require(type(ticket) is str and ticket and ticket not in owners.values() and
                        event.get('scheduler_owned') is True and event.get('paused') is False and
                        event.get('exclusive_control') is True and zero(event,'collectives') and
                        event.get('pending_operation') is False,'RESERVATION')
                owners[i]=ticket
            require(ticket==owners[i] and event.get('epoch_intact') is True
                    and event.get('exclusive_control') is True
                    and event.get('admission_closed') is True,'FOREIGN_OR_LOST_PAUSE')
            if phase in ('drained',outcome):
                require(all(w.get('operation')==op for w in event.get('workers',())),
                        'STALE_WORKER_OPERATION')
            if phase in ('drained',outcome,'release_ready'):
                require(event.get('paused') is True and event.get('scheduler_owned') is True and
                        event.get('has_work') is False and event.get('admission_closed') is True and
                        zero(event,'requests','running','waiting','streaming','batch_queue','async_results',
                             'active_sequences','pending_submissions','cache_readers'),'DRAIN_INCOMPLETE')
            if phase=='release_ready':
                require(event.get('cache_checked') is True and event.get('ready_to_release') is True
                        and event.get('same_binding_state') is True,'NOT_READY_TO_RELEASE')
            if phase=='resume':
                require(event.get('paused') is False and event.get('peer_completed') is True and
                        type(event.get('attempts')) is int and event['attempts']==1,'PARTIAL_RESUME')
            if phase=='verified':
                require(event.get('healthy') is True and event.get('paused') is False and
                        event.get('owner_released') is True and event.get('binding_expected') is True
                        and event.get('audit_matches') is True and event.get('admission_closed') is True,
                        'POST_STATE')
        require(len(set(sends+replies))==4,'DUPLICATE_EVENT')
        if phase in ('drained','resume'):
            require(max(sends)<min(replies),'SEQUENTIAL_'+phase)
        if phase in ('drained',outcome):
            proof=review_replicas(ctx,census,engine_boots,events,stage=phase,ingress=barrier)
            require(sum(proof['engines'].values())==len(ctx.ranks),'WORKER_COVERAGE')
        previous=max(replies)
    final=trace['reopen']
    if dual:
        review_reopen(ctx, census, ingress, final, previous)
    else:
        require(final.get('operation')==op and
                all(type(final.get(k)) is type(v) and final[k]==v for k,v in stamp.items()) and
                type(final.get('sequence')) is int and final['sequence']>previous and
                type(final.get('api')) is int and final['api']==0 and final.get('verified_both') is True, 'EARLY_REOPEN')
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


def visual_cycle(ctx, census, engine_boots, trace, *, outcome, model, name):
    """Additionally check both local image caches. Never infer this from a KV reset.

    Encoder snapshots are attached to the same drain and terminal scheduler and worker
    receipts already checked by cycle. No separate cache RPC is performed here.
    """
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    from fault_injection.b3.service_visual_cache import verify_drained, verify_empty

    require(name in PATCH_NAMES and model in ('q4','v41') and outcome in ('applied','rolled_back'),
            'ENCODER_SCOPE')
    result=cycle(ctx,census,engine_boots,trace,outcome=outcome)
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
