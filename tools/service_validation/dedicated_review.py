"""Independent replay of the dedicated single-host workloads. Never sends an RPC."""
import hashlib
import json
import tarfile
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_pair(rows, boots):
    require(isinstance(rows,list) and len(rows)==len(boots)==2,'PAIR_LENGTH')
    for rank,row in enumerate(rows):
        require(type(row['rank']) is int and row['rank']==rank and row['ok'] is True,'RANK')
        if 'boot' in row:
            require(row['boot']==boots[rank],'BOOT')


def check_members(rows, members, boots, *, worker=False):
    """The persisted order is engine then measured TP slot, never numeric rank."""
    require(type(rows) is list and len(rows)==len(members)==len(boots)>0,'MEMBER_COUNT')
    for row,rank,boot in zip(rows,members,boots,strict=True):
        require(type(row['rank']) is int and row['rank']==rank and row['ok'] is True,'RANK')
        if worker or 'boot' in row:
            require(row.get('boot')==boot,'BOOT')


def review_calls(calls, *, single=False, q4_tp=False, budget=False, profile=None, prefix_enabled=None):
    """The order below belongs to the pinned implementation, not an engine ABI."""
    state = [('is_scheduler_paused',False),('is_running',True),('has_work',False)]
    paused = [('is_scheduler_paused',True),*state[1:]]
    step = [('collective_rpc',None)]
    engines = 1 if single else 2
    require(not q4_tp or single,'TP_PROFILE')
    if profile is None:  # historical two-worker captures
        profile = 'v41' if single and not q4_tp else 'q4'
    if prefix_enabled is None:
        prefix_enabled = profile=='q4'
    require(profile in ('q4','v41') and type(prefix_enabled) is bool,'CALL_PROFILE')
    prefix = [('reset_prefix_cache',True)] if prefix_enabled else []
    pause = 'pause_scheduler' if profile=='v41' else 'pause_generation'
    work=step*(4 if budget else 2)
    plan = [*state,(pause,None),*paused,*work,*prefix,
            ('reset_encoder_cache',None),*step,*paused,('resume_scheduler',None),*state]
    _call_sequence(calls,plan,state,engines)


def _call_sequence(calls,plan,state,engines):
    extra = len(calls)-len(plan)
    require(0<=extra<=63*3 and not extra%3,'MISSING_CALL')
    prev = 0
    for step in range(0,extra,3):
        for j,(label,expected) in enumerate(state):
            call=calls[step+j]
            require(call['method']==label and prev<=call['start']<=call['end'],'RETRY_NOT_READ_ONLY')
            vals=call['results']
            require(type(vals) is list and len(vals)==engines and all(type(x) is bool for x in vals)
                    and (any(vals) if j==2 else all(x is expected for x in vals)),'RETRY_NOT_BUSY')
            prev=call['end']
    calls=calls[extra:]
    for call, (label,expected) in zip(calls,plan):
        require(call['method']==label and prev <= call['start'] <= call['end'],'CALL_SEQUENCE')
        if label!='collective_rpc':
            got = call['results']
            require(isinstance(got,list) and len(got)==engines and all(x is expected for x in got),'ENGINE_RESULT')
        prev = call['end']


def check_apis(ev, apis, run):
    return _barriers(ev,apis,run,('before','drained_apis','release_apis','after'))


def check_held_stop(ev,apis,run):
    """A two-engine Q4 stop under isolation has no cache reset, resume or release."""
    require(len(apis)==1 and set(ev['engines'])=={0,1} and ev['profile']=='exclusive-q4'
            and ev['stamp']['action']=='disable' and ev['stamp']['service']==run
            and not {'release_apis','after','verify','first_refusal','unverified_replies',
                     'rolled_back','no_write'}.intersection(ev),'UNEXPECTED_RELEASE')
    state=[('is_scheduler_paused',False),('is_running',True),('has_work',False)]
    plan=[*state,('pause_generation',None),('is_scheduler_paused',True),*state[1:],
          ('collective_rpc',None),('collective_rpc',None)]
    _call_sequence(ev['calls'],plan,state,2)
    return _barriers(ev,apis,run,('before','drained_apis'))


def _barriers(ev,apis,run,stages):
    require(len(apis) in (1,2) and ev['engines'] in ([0], [0,1], [1,0])
            and all(type(e) is int for e in ev['engines'])
            and all(type(a['frontend']['api_count']) is int and a['frontend']['api_count']==len(apis)
                    and a['frontend']['engines']==ev['engines']
                    and all(type(e) is int for e in a['frontend']['engines'])
                    and type(a['frontend']['api_index']) is int and a['frontend']['api_index']==i
                    for i,a in enumerate(apis)), 'API_COUNT')
    for field in ('api_pid','api_boot'):
        require(len({a[field] for a in apis})==len(apis), 'DUPLICATE_CLIENT')
    accepted = []
    nonces = set()
    for stage in stages:
        require(set(ev[stage])=={str(i) for i in range(len(apis))},'API_SET')
        receipts=[ev[stage][str(i)] for i in range(len(apis))]
        marker=receipts[0]['query']
        require(all(marker==r['query'] for r in receipts) and marker['operation']==ev['operation'] and
                marker['run']==run and marker['nonce'] not in nonces,'API_BARRIER')
        nonces.add(marker['nonce'])
        for i, (r, api) in enumerate(zip(receipts,apis)):
            require(all(type(r[k]) is int and r[k]>=0 for k in ('api','pid','inflight','unfinished','accepted','complete'))
                    and r['api']==i==api['frontend']['api_index'] and api['api_pid']==r['pid']
                    and api['api_boot']==r['boot'] and r['run']==run and r['failed'] is False
                    and r['inflight']==r['unfinished']==0 and r['accepted']==r['complete'],'API_REPLY')
        accepted.append([r['accepted'] for r in receipts])
    require(all(x==accepted[0] for x in accepted),'DURING_SWITCH')
    return accepted[0]


def replica_stages(apis,ev,*,census=None):
    """Check the startup census against every engine for a successful switch.

    This is only the service/worker identity portion of the review. Its
    coverage is independent of task-specific reader, cache and byte proofs.
    """
    from dcatpfi_tools.service_replicas import merge_views
    from fault_injection.b3.service_snapshot_ownership import Owners
    owners=Owners.bind(merge_views(apis) if census is None else census,apis[0]['identity'])
    stages=['drained','applied','verify']
    if 'allocation_budget' in ev:
        require(ev['stamp']['action']=='enable' and 'remaining_budget' in ev,'SNAPSHOT_STAGES')
        stages=['budget','drained','reserved','applied','verify']
    else:
        require(not {'budget','reserved','remaining_budget'}.intersection(ev),'UNEXPECTED_STAGE')
    require(ev['engines']==list(apis[0]['frontend']['engines']) and len(owners.tp)==len(ev['engines']),
            'ENGINE_COVERAGE')
    return {k:owners.phase(ev[k],stage=k,operation=ev['operation'],stamp=ev['stamp']) for k in stages}


def switch(record, key, apis, action, permit):
    run,owner,generation,name=key
    stamp=dict(service=run,owner=owner,generation=generation,action=action)
    ev=record['evidence']
    boots=[x['boot'] for x in apis[0]['identity']]
    enabled=action=='enable'
    require(record['exit_code']==0 and record['outcome']=='applied' and
            record['qualification_granted'] is False and record['recovery_proven'] is (not enabled)
            and ev['name']==name and ev['stamp']==stamp and ev['started_inflight']==0,'SWITCH')
    single=apis[0]['frontend']['engines']==[0]
    front=apis[0]['frontend']
    profile=front['profile']
    v41=profile=='v41'
    require(profile in ('q4','v41') and front['run']==run and type(generation) is int and generation>0
            and type(ev['stamp']['generation']) is int and type(ev['operation']) is str and ev['operation'],
            'CONTROL_IDENTITY')
    if single:
        require(len(apis)==1 and apis[0]['members']==[0,1] and len(boots)==2
                and all(x['profile']==('v41-tp2-ep2' if v41 else 'q4-tp2')
                        and type(x['rank']) is int and x['rank']==i and x['prefix'] is (not v41)
                        for i,x in enumerate(apis[0]['identity'])),'SINGLE_LAYOUT')
        layout=[(0,0),(0,1)]
        prefix=not v41
    else:
        from dcatpfi_tools.service_replicas import merge_views
        census=merge_views(apis)
        require(census['phase']=='startup' and census['lb']=='internal','REPLICA_SCOPE')
        if len(apis)==1:
            replica_stages(apis,ev,census=census)
        else:  # retain only the historic two-frontend development case
            require(census['development_only'] and census['tp']=={0:[0],1:[1]},'LEGACY_FRONTENDS')
        layout=[(e,r) for e in range(2) for r in census['tp'][e]]
        prefix=census['prefix']
    members=[rank for _,rank in layout]
    require(len(set(boots))==len(members) and all(type(b) is str and b for b in boots),'WORKER_BOOTS')
    if enabled:
        require(permit['boots']==dict(zip(map(str,members),boots,strict=True))
                and set(permit['targets'][name])==set(permit['boots']),'PERMIT_MEMBERS')
    require(ev['profile']==('exclusive-v41' if v41 else 'exclusive-q4') and
            ev.get('prefix_disabled',False) is (not prefix), 'PROFILE')
    budget='allocation_budget' in ev
    require(not budget or enabled,'UNEXPECTED_BUDGET')
    review_calls(ev['calls'],single=single,budget=budget,profile=profile,prefix_enabled=prefix)
    check_members(ev['prepared_workers'],members,boots,worker=True)
    for (engine,rank),row in zip(layout,ev['prepared_workers'],strict=True):
        if not single:
            require(type(row['engine']) is int and row['engine']==engine
                    and row['stage']=='status' and row['run']==run,'PREPARE_ENGINE')
        pending=(row['encoder']['caches']['_pending_encoder_cache_copies'] if v41 else row['encoder']['request_inputs'])
        require(type(pending) is int and pending==0 and row['synchronized'] is True
                and row['binding']==(None if enabled else key),'PREPARE_OWNER')
    totals=check_apis(ev,apis,run)
    stages=('budget','drained','reserved','applied','verify') if budget else ('drained','applied','verify')
    for stage in stages:
        check_members(ev[stage],members,boots,worker=True)
        for (engine,rank),row in zip(layout,ev[stage],strict=True):
            require(row['stage']==stage and row['operation']==ev['operation'] and
                    all(type(row[k]) is type(v) and row[k]==v for k,v in stamp.items()) and row['site']==ev['site']
                    and row['name']==name and type(row['engine']) is int and row['engine']==engine
                    and row['synchronized'] is True and
                    (row['encoder']['caches']['_pending_encoder_cache_copies']==0 if v41 else
                     row['encoder']['request_inputs']==0),'WORKER_STEP')
            armed=enabled != (stage in ('budget','drained','reserved'))
            require(row['binding']==(key if armed else None) and
                    (not armed or type(row['binding'][2]) is int),'BINDING')
            if enabled and stage!='verify':
                require(row['permit']==permit['sha256'] and
                        row['witness']==permit['targets'][name][str(rank)],'TRIAL_IDENTITY')
            if stage=='verify':
                cleared=(dict(encoder_cache=0,tmp_encoder_cache=0,cpu_encoder_cache=0,cached=0,
                              _pending_encoder_cache_copies=0) if v41 else dict(encoder_outputs=0))
                require(row['encoder']['caches']==cleared and
                        all(type(n) is int for n in row['encoder']['caches'].values()),'ENCODER_CACHE')
            if stage in ('budget','drained','reserved'):
                require(row['ready'] is True,'DRAIN')
            elif enabled:
                require(row['binding_verified'] is True,'INSTALL')
            else:
                require(row['idle_audit'] is row['restored'] is row['bytes_verified'] is True
                        and all(type(row[k]) is int and row[k]==0 for k in ('hooks','owners','leases','bindings')),
                        'NOT_RESTORED')
    require(json.dumps(record['ranks'],sort_keys=True)==json.dumps(ev['verify'],sort_keys=True),
            'FINAL_SWITCH')
    return totals


def address_reads(doc, label, samples, q4):
    """The existing producer, two displaced slots, then a later real KV reader."""
    counters='cache' if q4 else 'joint_cache'
    reader='generic_block_sparse_attention' if q4 else 'npu_sparse_flash_mla'
    last=[(0,0),(0,0)]
    steps=[]
    for i in range(len(samples)):
        reports=[r['value']['report'] for r in doc(label+'-query-'+str(i))['ranks']]
        current=[]
        for rank,r in enumerate(reports):
            c=r[counters]
            require(r['mode']=='misdirect_kv' and r['role']=='main_cache' and r['reader']==reader
                    and r['missing']==0 and r['persistent_writes']==0 and r['steps']>0
                    and c['writers']>=c['address_pairs']==c['changed']>=
                    c['read_address_pairs']==c['read_misdirected']>0,'KV_ADDRESS_READ')
            n,m=c['address_pairs'],c['read_address_pairs']
            require(n>last[rank][0] and m>last[rank][1], 'KV_ADDRESS_STALLED')
            if q4:
                require(sum(r['main_writes'].values())>0 and sum(r['gbsa'].values())>0
                        and set(r['main_writes'])<={'independent','lightning_v2'}
                        and set(r['gbsa'])<={'out','copy'},'KV_ADDRESS_GBSA')
            else:
                require(r['swa_band']['checked']>0,'KV_ADDRESS_SWA')
            current.append(dict(rank=rank,changed=n-last[rank][0],later_reads=m-last[rank][1]))
            last[rank]=n,m
        require(last[0]==last[1] and reports[0]['membership_sha256']==reports[1]['membership_sha256'],
                'KV_ADDRESS_RANK_DRIFT')
        steps.append(current)
    return dict(reader=reader,version='3.0.0' if q4 else '3.1.0',waves=steps,
                sites=doc(label+'-open')['evidence']['site'],
                recovery='drain_prefix_invalidate' if q4 else 'drain_no_prefix',
                kv_bytes_restored=False)


def review_cycle(doc, label, apis, permit, name, public, program, *, producers=False, boundary=False, ep_layout=None, previous=False, replicated=False, route_plan=None, soak=None, tp_inputs=None, head=False):
    boots=[x['boot'] for x in apis[0]['identity']]
    run=apis[0]['frontend']['run']
    def command(phase, action):
        record=doc(label+'-'+phase)
        cmd=doc(label+'-'+phase+'-command')
        require(cmd['argv'][:2]==[program,action] and cmd['exit']==record['exit_code']==0,'CLI')
        if head or tp_inputs is not None or soak or replicated or ep_layout is not None and len(apis[0]['members'])>2:
            from dcatpfi_tools.records import section
            expected=[program,action,section(public) if cfe else public]
            require((phase=='open' and not head and tp_inputs is None and cmd['argv'][:3]==expected)
                    or cmd['argv']==expected,'DP_CLI_TARGET')
        return record
    address=name=='b3.row40.kv_misdirect.in_block'
    def response(phase, indices):
        rows=doc(label+'-'+phase)
        require([x['index'] for x in rows]==indices,'REQUEST_SET')
        for row in rows:
            choice,=row['response']['choices']
            length=66 if soak and row['index']>8 else 8 if address else 4
            if tp_inputs is not None:
                from .visual_cases import TP_DECODE
                length=TP_DECODE
                require(row['input_sha256']==tp_inputs[row['index']]
                        and row['response']['usage']['completion_tokens']==length,'TP_BODY')
            if soak:
                require(row['input_sha256']==soak['hashes'][row['index']], 'SOAK_BODY')
            require(choice['index']==0 and choice['token_ids']==row['tokens'] and len(row['tokens'])==length,
                    'RESPONSE')
        return rows
    cfe=program=='dcatpfi-registry'
    members=apis[0]['members']
    shown=command('show','show')
    require(shown['service']==run and shown['identity']==apis[0]['identity'],'SHOW_IDENTITY')
    check_members(shown['ranks'],members,boots)
    for item in shown['ranks']:
        require(item['value']['supported'] is True,'TARGET')
    opened=command('open','enable' if cfe else 'inject')
    active=opened['active_key']
    key=active['key']
    require(key[0]==run and key[3]==name==active['name'] and active['owner']==key[1],'OWNER')
    samples=[[0],[1],[2]] if apis[0]['frontend']['engines']==[0] else [[0,1],[2,3],[4,5,6]]
    tp=name=='b3.row38.communication_quant.entry'
    if ep_layout is not None:
        require(producers and apis[0]['identity'][0]['profile']=='q4'
                and apis[0]['frontend']['engines']==[0,1],'EP_READ_DEPLOYMENT')
    if ((tp or address or head or producers) and apis[0]['identity'][0]['profile']=='q4-tp2') or ep_layout is not None:
        samples=[[0],[1],[2,3],[4,5,6]]
    if producers and opened['evidence']['discovery'][str(members[0])]['dispatch'].get('batch_axis') in (
            'v1_request_suffix.1','v1_shared_suffix.1','v1_routed_suffix.1'):
        from tools.service_validation.visual_cases import ep_shared_samples
        require(apis[0]['frontend']['engines']==[0] and all(
                w['capacity']==8 and w['profile']=='v41-tp2-ep2' for w in apis[0]['identity']),
                'V1_BATCH_PROFILE')
        samples=ep_shared_samples()
        if opened['evidence']['discovery'][str(members[0])]['dispatch']['batch_axis']=='v1_routed_suffix.1':
            from tools.service_validation.visual_cases import routed_samples
            samples=routed_samples()
    if ep_layout is not None and opened['evidence']['discovery'][str(members[0])]['dispatch'].get('scale_domain'):
        from tools.service_validation.visual_cases import ep_shared_samples
        samples=ep_shared_samples()
    if boundary:
        from tools.service_validation.visual_cases import boundary_samples
        require(producers and apis[0]['identity'][0]['profile']=='q4-tp2','BOUNDARY_SCOPE')
        samples=boundary_samples()
    if replicated:
        from tools.service_validation.visual_cases import ep_shared_samples
        require(ep_layout is None and producers and not previous and not boundary and
                len(apis)==1 and set(apis[0]['frontend']['engines'])=={0,1} and all(
                type(w['capacity']) is int and w['capacity']>0 and
                w['runtime']['capacity']==w['capacity'] and w['profile']=='q4'
                for w in apis[0]['identity']), 'DP_QUERY_DEPLOYMENT')
        samples=ep_shared_samples()
    if previous:
        from tools.service_validation.visual_cases import previous_samples
        require(ep_layout is not None and producers and not boundary,'PREVIOUS_DEPLOYMENT')
        samples=previous_samples()
    if route_plan is not None:
        from fault_injection.b3.service_expert_binding import ROUTE_NAMES
        require(ep_layout is not None and name in ROUTE_NAMES and not replicated and
                not previous and not boundary,'ROUTE_VARIANT')
        samples=route_plan['indices']
    if soak:
        require(producers and name=='b3.row9.quant_saturation' and not route_plan
                and not previous and not boundary and (replicated != (ep_layout is not None)),
                'SOAK_ROLE')
        samples=soak['registry' if cfe else 'dcat']
    base=response('base',samples[0])
    before=switch(opened,key,apis,'enable',permit)
    hits, readers, consumed = ([0]*len(members) for _ in range(3))
    waves=[]
    for i,indices in enumerate(samples):
        wave=response('wave-'+str(i),indices)
        if i==0:
            injected=wave
        reply=command('query-'+str(i),'status' if cfe else 'query')
        require(reply['service']==run and reply['active_key']==active and
                reply['identity']==apis[0]['identity'],'PINNED_BINDING')
        check_members(reply['ranks'],members,boots)
        delta=[[],[],[]]
        for j,r in enumerate(reply['ranks']):
            value=r['value']
            report=value['report']
            counts=report['attempts']
            require(value['owner']==key[1] and not report['idle'] and report['pins']>0
                    and report['first_failure'] is None and not report['rejected']
                    and not counts.get('failed',0),'QUERY_FAILURE')
            for seq,totals,v in zip(delta,(hits,readers,consumed),
                                     (counts.get('hits',0),report['readers'],counts.get('consumed',0))):
                require(type(v) is int and totals[j]<=v,'COUNTER_REGRESSION')
                seq.append(v-totals[j])
                totals[j]=v
            require(delta[0][j]<=delta[2][j]<=delta[1][j],'UNCONSUMED_WRITE')
        waves.append(dict(hits=delta[0],images=delta[1],calls=delta[2]))
    clean=command('clean','disable' if cfe else 'clean')
    end=switch(clean,key,apis,'disable',permit)
    require(sum(end)-sum(before)==sum(map(len,samples)) and all(b>=a for a,b in zip(before,end)),'TRAFFIC_ACCOUNTING')
    previous=[r['value']['report'] for r in reply['ranks']]
    final=[r['final'] for r in clean['evidence']['applied']]
    if head:
        from .paired_head import single_delivery
        single=single_delivery(doc,label,apis[0],permit,opened,clean,samples,response)
    elif soak:
        from .saturation_review import final_reads
        extra=final_reads(apis,opened['evidence'],clean['evidence']['prepared_workers'],previous,final,
                          key,ep_layout)
    elif replicated:
        from tools.service_validation.replica_projection_review import last_read as replica_tail
        extra=replica_tail(previous,[r['report'] for r in clean['evidence']['prepared_workers']],final,
                           engines=tuple(w['replica']['engine'] for w in apis[0]['identity']))
    elif ep_layout is None:
        require(final==previous,'LAST_READ')
    else:
        from tools.service_validation.ep_scale_review import last_read
        dispatch=opened['evidence']['discovery'][str(members[0])]['dispatch']
        packet=None
        if dispatch['domain']=='allgather_source_to_local_slot.1':
            from fault_injection.b3.environment import fingerprint
            packet=dict(epoch=fingerprint([key,opened['evidence']['operation'],ep_layout.identity]),
                        mode=dispatch['mode'])
            if dispatch.get('layer_axis')=='ep_stack.1':
                from tools.service_validation.ep_layer_review import last_read
                packet['paths']=dispatch['paths']
                if len(members)>2:
                    from dcatpfi_tools.service_replicas import merge_views
                    from fault_injection.b3.service_snapshot_ownership import Owners
                    from fault_injection.b3.service_expert_join import GatherColumns
                    roster=Owners.bind(merge_views(apis),apis[0]['identity'])
                    require(dispatch.get('column_return')=='dp_tp.1','EP_COLUMN_RETURN')
                    packet.update(owners=roster,name=name,columns=GatherColumns(roster,apis[0]['identity']))
                from fault_injection.b3.service_expert_layers import check_prefix
                prepared=clean['evidence']['prepared_workers']
                refs=['frame_source' in row['report'] for row in prepared]
                require(all(refs) or not any(refs),'EP_PARTIAL_REFERENCE')
                for row,final_report,prior in zip(prepared,final,previous,strict=True):
                    report=row['report']
                    require(report['records'][:prior['steps']]==prior['records'],'EP_BEFORE_CLEAN')
                    check_prefix(report,final_report,row['rank'],referenced=all(refs))
        if dispatch.get('routing_reader') is not None:
            from . import ep_route_review
            from dcatpfi_tools.service_replicas import merge_views
            from fault_injection.b3.service_snapshot_ownership import Owners
            roster=Owners.bind(merge_views(apis),apis[0]['identity'])
            require(packet is not None and dispatch['recovery']=='temporary_route','EP_ROUTE_HEADER')
            extra=ep_route_review.last_read(previous,clean['evidence']['prepared_workers'],final,
                                            owners=roster,layout=ep_layout,k=dispatch['k'],
                                            epoch=packet['epoch'],name=name,
                                            paths=dispatch['paths'] if dispatch.get('layer_axis')=='ep_routes.1' else ())
        else:
            extra=last_read(previous,final,tuple(apis[0]['members']),ep_layout,dispatch['k'],packet=packet)
    for phase in ('idle','final'):
        audit=doc(label+'-'+phase)
        require(audit['service']==run and audit['active_key'] is None and audit['inflight']==0,'ACTIVE')
        require(audit['identity']==apis[0]['identity'],'AUDIT_IDENTITY')
        check_members(audit['ranks'],members,boots)
        for r in audit['ranks']:
            v=r['value']
            require(v['owner'] is None and v['report']==dict(idle=True,pins=0),'NOT_IDLE')
    restored=response('restored',samples[0])
    require(all(a['input_sha256']==b['input_sha256']==c['input_sha256']
                for a,b,c in zip(base,injected,restored)),'INPUT_DRIFT')
    result=dict(variant=name,public=public,program=program,generation=key[2],
                operation=[r['evidence']['operation'] for r in (opened,clean)],
                hits=hits,images=readers,calls=consumed,waves=waves,
                persistent=all(sum(w['hits'])>0 for w in waves),both=all(hits),
                changed=[a['tokens']!=b['tokens'] for a,b in zip(base,injected)],
                text_changed=[a['text']!=b['text'] for a,b in zip(base,injected)],
                restored_equal=[a['tokens']==b['tokens'] for a,b in zip(base,restored)],
                counts_before=before,counts_after=end,states_restored=True,qualification_granted=False)
    if ep_layout is not None or replicated:
        result['tail_dummy_steps']=extra
    if head:
        result['head']=single
        result['readers']=result.pop('images')
        # A non-owner legitimately has zero local changes on row 12.
        result['both_read']=all(result['readers'])
        for w in waves:
            w['readers']=w.pop('images')
    if address:
        result['address']=address_reads(doc,label,samples,apis[0]['identity'][0]['profile']=='q4-tp2')
    if tp or address:
        result['readers']=result.pop('images')
        for w in waves:
            w['readers']=w.pop('images')
            require(min(w['hits'])>0 and min(w['readers'])>0, 'NO_CONTINUOUS_ADDRESS' if address else 'NO_CONTINUOUS_SUM')
    if tp:
        from tools.service_validation.tp_entry_review import review_steps
        result['sum']=review_steps(apis,opened,clean,doc,label,samples,continuity=tp_inputs is not None)
    return result


def review(archive, *, tp_profile=False):
    from dcatpfi_tools.service_replicas import merge_views
    def sha(raw):
        return hashlib.sha256(raw).hexdigest()
    with tarfile.open(archive) as tg:
        require(len(tg.getnames())==len(set(tg.getnames())),'DUPLICATE_FILE')
        def read(member):
            info=tg.getmember(member)
            require(info.isfile(),'FILE')
            return tg.extractfile(info).read()
        def doc(name):
            return json.loads(read('device/'+name+'.json'))
        inputs=read('in/inputs.json')
        refs=json.loads(inputs)
        for part,files in [('in',refs),('check',json.loads(read('check/files.json'))),('device',doc('files'))]:
            for path,digest in files.items():
                require(sha(read(part+'/'+path))==digest,'SHA_'+path)
        manifest=json.loads(read('in/build.json'))
        wheel=manifest['sha256']
        require(refs[manifest['wheel']]==wheel and manifest['clean_builds']==2,'BUILD')
        for state in (doc('state'),json.loads(read('check/state.json'))):
            require(state['inputs']==sha(inputs) and state['phase']=='FINISHED'
                    and state['qualification_granted'] is False,'INCOMPLETE')
        guard=[json.loads(l) for l in read('bounded.jsonl').splitlines()]
        require(guard[0]['phase']=='begin' and guard[-1]['phase']=='guard_ended'
                and not any(x['phase']=='check_error' for x in guard),'GUARD')
        apis=doc('startup')
        argv=doc('starting')['argv']
        require(argv.count('--api-server-count')<=1,'DUPLICATE_COUNT')
        if '--api-server-count' in argv:
            require(argv[argv.index('--api-server-count')+1]==str(len(apis)),'COUNT_DRIFT')
        single=apis[0]['frontend']['engines']==[0]
        profile=json.loads(read('in/profile.json'))
        tp=profile.get('protocol')=='tp-sum'
        require(type(tp_profile) is bool and
                (profile.get('measurement')=='tp-profiler' and tp if tp_profile
                 else 'measurement' not in profile), 'MEASUREMENT_SCOPE')
        port=argv[argv.index('--port')+1]
        address=profile.get('protocol')=='kv-address'
        require(not address or single,'ADDRESS_REQUIRES_SINGLE')
        head=profile.get('protocol')=='q4-tp-head'
        if head:
            require(single and port=='19729' and profile==dict(model='q4',api_count=1,
                    operation='dedicated-visual',protocol='q4-tp-head')
                    and [x['phase'] for x in guard]==['begin','guard_ended'],'SINGLE_HEAD_PROFILE')
        q4_tp=(tp or address or head) and port=='19729'
        require(not tp or single, 'TP_REQUIRES_TWO_MEMBERS')
        if q4_tp:
            view,=apis
            require(view['frontend']['api_count']==1 and view['tp_groups']=={'0':[0,1]}
                    and view['members']==[0,1] and '--enable-expert-parallel' not in argv
                    and all(x['profile']=='q4-tp2' and x['tp']==[0,1] and x['ep'] is None
                            and x['capacity']==8 and x['runtime']['runner']=='v2'
                            and x['prefix'] is x['async_scheduling'] is True for x in view['identity']),
                    'Q4_TP2_TOPOLOGY')
        elif single:
            require(port=='19731','MODEL_PORT')
            view,=apis
            require(view['frontend']['engines']==[0] and view['frontend']['api_count']==1
                    and view['tp_groups']=={'0':[0,1]} and view['members']==[0,1]
                    and all(x['profile']=='v41-tp2-ep2' and x['tp']==x['ep']==[0,1]
                            and x['capacity']==1 and x['runtime']['runner']=='v1'
                            and x['prefix'] is x['async_scheduling'] is False for x in view['identity']),
                    'V41_TOPOLOGY')
        else:
            require(port=='19729','MODEL_PORT')
            census=merge_views(apis)
            require(census['tp']=={0:[0],1:[1]} and census['ep']==[0,1] and
                    census['async_scheduling'] is census['prefix'] is True,'Q4_TOPOLOGY')
        permit=doc('permit-scope')
        pre=json.loads(read('check/precheck.json'))
        require(pre['argv']==doc('starting')['argv'] and pre['devices_used'] is False
                and all(x['dedicated'] and x['scheduler_sources']==pre['sources'] for x in apis),'START')
        require(pre.get('tp_profile',False) is tp_profile
                and doc('starting').get('tp_profile',False) is tp_profile, 'MEASUREMENT_START')
        if address:
            require(pre['variants']=={'b3.row40.kv_misdirect.in_block':'kv.misdirect.in_block'}
                    and set(permit['targets'])==set(pre['variants']),'ADDRESS_SCOPE')
        if tp:
            require(pre['variants']=={'b3.row38.communication_quant.entry':'comm.allreduce_quant.entry'},
                    'TP_SCOPE')
        if head:
            from fault_injection.b3.service_head_replica import NAMES
            from dcatpfi_tools.b3_public_names import service_public_names
            aliases={v['internal_name']:k for k,v in service_public_names().items() if v['internal_name'] in NAMES}
            require(pre['variants']==aliases and set(aliases)==set(NAMES)==set(permit['targets'])
                    and all(x['software']['sha256']==pre['software']['sha256'] for x in view['identity']),
                    'SINGLE_HEAD_SCOPE')
        tp_inputs=None
        if 'continuity' in profile:
            from . import visual_cases as vc
            require(tp and not tp_profile and q4_tp and profile==dict(
                model='q4',operation='dedicated-visual',protocol='tp-sum',api_count=1,
                continuity=vc.TP_CONTINUITY),'TP_LONG_PROFILE')
            images=json.loads(read('in/images.json'))
            require(len(images)==len({i['sha256'] for i in images})==7,'TP_LONG_IMAGES')
            tp_inputs=[sha(json.dumps(vc.request(image,vc.TP_DECODE),sort_keys=True).encode())
                       for image in images]
        results=[]
        for name,public in pre['variants'].items():
            for program,prefix in [('dcat','dcat-'),('dcatpfi-registry','cfe-')]:
                label=prefix+public.split('.')[-1]
                cycle=review_cycle(doc,label,apis,permit,name,public,program,tp_inputs=tp_inputs,head=head)
                if tp:
                    for i in range(len(cycle['waves'])):
                        reports=[r['value']['report'] for r in doc(label+'-query-'+str(i))['ranks']]
                        require(all(('tp_profile' in r) is tp_profile for r in reports),
                                'MEASUREMENT_REPORT')
                results.append(cycle)
        results.sort(key=lambda x:x['generation'])
        head_proof={}
        if head:
            done=doc('completed')
            require(done['run']==view['frontend']['run'] and doc('release')['exit']==0 and
                    done['qualification_granted'] is False,'HEAD_RUN')
            for c,result in zip(results,done['results'],strict=True):
                tag=('dcat-' if c['program']=='dcat' else 'cfe-')+c['public'].split('.')[-1]
                require(result==doc(tag+'-result') and result['entry']==c['program']
                        and result['name']==c['variant'] and result['public']==c['public']
                        and result['owner']==doc(tag+'-open')['active_key']
                        and result['continued'] and result['audit'] and c['persistent'] and c['both_read']
                        and result['waves'][-1]['hits']==c['hits']
                        and result['waves'][-1]['readers']==c['readers'],'HEAD_COMPLETION')
            end=doc('ending')
            require(end['identity']==view['identity'] and end['service']==done['run']
                    and end['inflight']==0 and all(r['value']['owner'] is None and
                    r['value']['report']==dict(idle=True,pins=0) for r in end['ranks']),'HEAD_END')
            check_members(end['ranks'],view['members'],[w['boot'] for w in view['identity']])
            head_proof=dict(single_tp_cycles=len(results),
                            both_read_and_continued=sum(c['persistent'] and c['both_read'] for c in results),
                            order_demonstrated=sum(c['head']['order_demonstrated'] is True for c in results))
            require([(c['variant'],c['program']) for c in results]==
                    [(n,entry) for n in NAMES for entry in ('dcat','dcatpfi-registry')],'HEAD_SEQUENCE')
        require(len(results)==len(doc('completed')['results'])==doc('release')['completed']==(8 if head else 2 if tp or address else 4 if single else 8) and
                len(set(x for r in results for x in r['operation']))==2*len(results) and
                [r['generation'] for r in results]==list(range(1,len(results)+1)),'GENERATIONS')
        require(doc('ending')['active_key'] is None and doc('release')['removed'] is True,'RELEASE')
        return dict(wheel=wheel,inputs=sha(inputs),manifest=sha(read('device/files.json')),
                    **({'measurement_only':True} if tp_profile else {}),
                    archive=sha(Path(archive).read_bytes()),cycles=results,**head_proof,
                    both_and_persistent=sum(r['persistent'] and r['both'] for r in results),
                    qualification_granted=False)
