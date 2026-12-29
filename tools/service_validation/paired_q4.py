"""Offline checks for the Qwen4 8181-derived dedicated instance.

Do not launch a service, issue a permit or send any RPC. The old dual-card
trial remains a separate, sealed workload. This path uses the actual engine,
TP, DP and EP groups and replays each CLI's receipts separately.
"""
from .dedicated_review import check_members, require, review_cycle


SERVED = 'Qwen4-35B-A3B'


def require_ep_detail(reports):
    """Full replay needs the original steps, even when all runtime counters agree."""
    for report in reports:
        if 'stream' not in report:
            continue  # Legacy reports already require a record per completed step.
        done=report['completed_steps']
        kept=len(report['records'])
        if done and not kept:
            raise ValueError('EP_DETAIL_MISSING 逐步验收缺少明细，请核实验收实例启动时 '
                             'DCAT_EP_DETAIL=acceptance 及首步采样预算')
        require(kept==done and report['sample_complete'] is True,
                f'EP_DETAIL_TRUNCATED 逐步验收仅保留 {kept}/{done} 步，请使用 '
                'DCAT_EP_DETAIL=acceptance 并将取证范围限制在采样预算内')


BATCH_LIMITS=(4096,8192)


def arguments(model,port,*,max_batched_tokens=4096):
    """Arguments for parsing inside a reference image, without any model load."""
    from dcatpfi_tools.service_dedicated_gate import ANOMALY,ENTRY
    require(type(port) is int and 0<port<65536 and port not in (8181,8182),'PRIVATE_PORT')
    require(type(max_batched_tokens) is int and max_batched_tokens in BATCH_LIMITS,'PAIRED_BATCH_LIMIT')
    return ['serve',model,'--host','127.0.0.1','--port',str(port),
            '--served-model-name',SERVED,'--api-server-count','1',
            '--trust-remote-code','--enable-prefix-caching','--enable-expert-parallel',
            '--max-num-seqs','32','--max-model-len','1048576','--max-num-batched-tokens',str(max_batched_tokens),
            '--gpu-memory-utilization','0.90','--enforce-eager',
            '--additional-config','{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,'
            '"enable_shared_expert_dp":true,"msmonitor_use_daemon":true}',
            '--data-parallel-size','2','--tensor-parallel-size','2','--data-parallel-size-local','2',
            '--reasoning-parser','qwen4','--enable-auto-tool-choice','--tool-call-parser','qwen4',
            '--worker-extension-cls','dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
            '--middleware',ANOMALY,'--middleware',ENTRY]


def configuration(options,cfg):
    from dcatpfi_tools.service_dedicated_gate import ANOMALY,ENTRY
    require(options.host=='127.0.0.1' and type(options.port) is int
            and 0<options.port<65536 and options.port not in (8181,8182)
            and options.api_server_count==1 and type(options.api_server_count) is int
            and options.served_model_name in (SERVED,[SERVED])
            and options.middleware==[ANOMALY,ENTRY],'PAIRED_INGRESS')
    require(cfg.enforce_eager is cfg.enable_prefix_caching is cfg.enable_expert_parallel is True
            and cfg.tensor_parallel_size==cfg.data_parallel_size==cfg.data_parallel_size_local==2
            and cfg.pipeline_parallel_size==cfg.decode_context_parallel_size==
                cfg.prefill_context_parallel_size==1 and cfg.enable_dbo is False
            and cfg.speculative_config is None and cfg.max_num_seqs==32
            and type(cfg.max_num_batched_tokens) is int and cfg.max_num_batched_tokens in BATCH_LIMITS
            and cfg.max_model_len==1048576
            and cfg.gpu_memory_utilization==0.90,'PAIRED_CONFIG')
    for key in ('enable_cpu_binding','multistream_overlap_shared_expert',
                'enable_shared_expert_dp','msmonitor_use_daemon'):
        require(cfg.additional_config.get(key) is True,'PAIRED_CONFIG_'+key)
    return dict(ingress=dict(cli=list(options.middleware),outer_to_inner=list(reversed(options.middleware))),
                port=options.port,capacity=cfg.max_num_seqs,asynchronous=cfg.async_scheduling,
                max_batched_tokens=cfg.max_num_batched_tokens,max_model_len=cfg.max_model_len)


def startup(apis,*,run,installed,expected):
    """Cross-check actual effective configuration. Unknown CLI defaults are not evidence."""
    from dcatpfi_tools.service_dedicated_worker import checked_replica
    from dcatpfi_tools.service_replicas import merge_views
    from dcatpfi_tools.service_dedicated_gate import ANOMALY,ENTRY
    require(type(expected['max_batched_tokens']) is int and expected['max_batched_tokens'] in BATCH_LIMITS,
            'PAIRED_BATCH_LIMIT')
    census=merge_views(apis)
    require(census['profile']=='q4' and census['width']==2 and census['run']==run
            and census['lb']=='internal' and census['port']==expected['port']
            and census['phase']=='startup' and census['api_count']==len(apis)==1
            and census['prefix'] is True and not census['development_only'],'PAIRED_CENSUS')
    first=apis[0]
    require(first['dedicated'] is True and expected['ingress']==dict(cli=[ANOMALY,ENTRY],
                outer_to_inner=[ENTRY,ANOMALY]) and first['dedicated_ingress']==dict(
                expected['ingress'],runtime_checked=True),'PAIRED_INGRESS')
    members=census['tp'][0]+census['tp'][1]
    require(len(set(members))==len(census['ep'])==4 and members==first['members']
            and type(installed) is str and len(installed)==64
            and all(c in '0123456789abcdef' for c in installed),'PAIRED_MEMBERS')
    from fault_injection.b3.service_model_manifest import check_members
    require(first.get('model_release')==check_members(first['identity']),'PAIRED_START_RELEASE')
    for identity in first['identity']:
        checked_replica(identity,('q4',2))
        runtime=identity['runtime']
        require(identity['software']['sha256']==installed and
                all(type(runtime[k]) is int and runtime[k]==expected[k] for k in
                    ('capacity','max_model_len','max_batched_tokens')) and
                (expected['asynchronous'] is None or runtime['asynchronous'] is expected['asynchronous']),
                'PAIRED_EFFECTIVE')
    return census


def stack_scope(apis,name):
    """Shared CLI names exist for both projections and experts. Check every real binding."""
    from fault_injection.b3.service_expert_binding import EP_ALL
    if name not in EP_ALL:
        return False
    targets=[row['sites'].get(name,{}).get('dispatch',{}) for row in apis[0]['sites']]
    stack=[x for x in targets if 'column_return' in x or 'layer_axis' in x]
    if not stack:
        return False
    require(len(stack)==len(targets)==4 and all(x.get('column_return')=='dp_tp.1' and
            x.get('layer_axis')=='ep_stack.1' for x in stack),'PAIRED_STACK_PARTIAL')
    return True


def route_scope(apis,census,selected):
    """Derive the expected *read-only* scope. Creates no permit or service binding."""
    from fault_injection.b3.service_snapshot_ownership import Owners
    from fault_injection.b3.service_expert_binding import ROUTE_NAMES
    from fault_injection.b3.service_expert_replica import verify_inputs
    from fault_injection.b3.service_admission import location_identity
    from fault_injection.b3.service_projection_plan import installed
    from dcatpfi_tools.service_replicas import merge_views
    names=tuple(selected)
    require(names and len(names)==len(set(names)) and len(apis)==1,'PAIRED_ROUTE_SCOPE')
    layered=all(stack_scope(apis,name) for name in names)
    require((layered or set(names)<=set(ROUTE_NAMES))
            and len(apis)==1 and census==merge_views(apis)
            and census['phase']=='startup' and census['profile']=='q4'
            and census['width']==2 and census['api_count']==1 and not census['development_only'],
            'PAIRED_ROUTE_SCOPE')
    view=apis[0]
    owners=Owners.bind(census,view['identity'])
    require(len(owners.members)==len(owners.ep)==4 and tuple(map(len,owners.tp))==(2,2)
            and tuple(r['rank'] for r in view['sites'])==owners.members and
            tuple(r['boot'] for r in view['sites'])==owners.boots,'PAIRED_ROUTE_MEMBERS')
    manifest,_=installed()
    targets={}
    for name in names:
        sites=[row['sites'].get(name,{}) for row in view['sites']]
        require(all(site.get('reason')=='ValueError SERVICE_READ_ONLY' and 'permit' not in site
                    and site.get('dispatch',{}).get('manifest')==manifest
                    and type(site.get('witness')) is str and len(site['witness'])==64
                    for site in sites),'PAIRED_ROUTE_TARGET')
        # Legacy single-layer grants and the new routed layer axis have distinct
        # witnesses. Neither is a quantization stack or may mix ABIs by member.
        routes=name in ROUTE_NAMES and any('layer_axis' in s['dispatch'] for s in sites)
        verify_inputs(sites,owners,name,layered=layered or routes)
        require(all(s['witness']==location_identity(ident,s['site'],s['method'],s['ownership'],
                                   dict(ticket=s['ticket'],dispatch=s['dispatch']))
                    for ident,s in zip(view['identity'],sites,strict=True)), 'PAIRED_ROUTE_WITNESS')
        targets[name]={str(r):x['witness'] for r,x in zip(owners.members,sites,strict=True)}
    return dict(boots=dict(zip(map(str,owners.members),owners.boots,strict=True)),targets=targets)


def grant_bytes(doc):
    """Absent only in legacy records that pinned canonical JSON."""
    try:
        record=doc('permit-wire')
    except (KeyError,FileNotFoundError):
        return None
    require(type(record) is dict and set(record)=={'text'} and type(record['text']) is str,
            'PAIRED_GRANT_RECORD')
    return record['text'].encode('utf8')


def verify_grant(record,wire,reason):
    """Reconcile a retained file, not a new authorization or expiry check."""
    import hashlib
    import json
    from fault_injection.b3.service_admission import _unique
    data=dict(record)
    digest=data.pop('sha256')
    require(set(data)=={'scope','boots','targets','expires'} and
            data['scope']=='isolated-development' and type(data['expires']) is int,reason)
    canonical=json.dumps(data,sort_keys=True,allow_nan=False)
    if wire is None:
        wire=canonical.encode()
    require(type(wire) is bytes and 0<len(wire)<=65536 and hashlib.sha256(wire).hexdigest()==digest,
            reason)
    parsed=json.loads(wire,object_pairs_hook=_unique)
    require(json.dumps(parsed,sort_keys=True,allow_nan=False)==canonical,reason)


def check_route_permit(apis,census,variant,record,*,wire=None):
    """Reconcile the original receipt, never mint or renew a grant on replay."""
    require(set(record)=={'boots','targets','scope','expires','sha256'}
            and record['scope']=='isolated-development' and type(record['expires']) is int
            and variant in record['targets'],'PAIRED_PERMIT')
    if 'model_release' in apis[0]:
        from dcatpfi_tools import service_dedicated_worker as worker
        from .paired_routes import routing_paths
        require(worker.selected_route(variant) and worker.selected_service().receipt==apis[0]['model_release']
                and set(record['targets'])<=set(worker.scope()) and routing_paths(apis[0],variant),
                'PAIRED_ROUTE_RELEASE')
        # A grant may also carry other roles. This cycle uses only the selected
        # role's four witnesses. The complete original wire remains pinned.
        targets={variant:record['targets'][variant]}
    else:
        targets=record['targets']
    expected=route_scope(apis,census,targets)
    require(record['boots']==expected['boots'] and targets==expected['targets'],
            'PAIRED_PERMIT_TARGETS')
    verify_grant(record,wire,'PAIRED_PERMIT_SHA')


def audit(status,apis):
    """No active binding across *all* Workers from the pinned generation."""
    view=apis[0]
    boots=[x['boot'] for x in view['identity']]
    require(status['exit_code']==0 and status['active_key'] is None
            and not status.get('status_unknown') and not status.get('recovery_required')
            and status['service']==view['frontend']['run'] and status['inflight']==0
            and status['identity']==view['identity'],'PAIRED_BUSY')
    check_members(status['ranks'],view['members'],boots)
    require(all(row['value']['owner'] is None and row['value']['report']==dict(idle=True,pins=0)
                for row in status['ranks']),'PAIRED_IDLE')


def cycle(doc,apis,permit,*,variant,public,program,owners,weight_layers=None,combined=None):
    """Use the installed manifest and the ordinary reader and undo checks."""
    from fault_injection.b3.service_projection_plan import installed as plan
    from dcatpfi_tools.b3_public_names import service_public_names
    from .qsa_producer_review import cycle as projection_cycle,grouped_cycle
    from fault_injection.b3.service_expert_binding import ROUTE_NAMES
    require(program in ('dcat','dcatpfi-registry') and
            service_public_names(model='q4',history=True)[public]['internal_name']==variant,'PAIRED_PUBLIC')
    from fault_injection.b3.service_text_replica import NAMES as TEXT
    from fault_injection.b3.service_cache_replica import NAMES as CACHE
    from fault_injection.b3.service_local_roles import NAMES as LOCAL
    from fault_injection.b3.service_head_replica import NAMES as HEAD
    from fault_injection.b3.service_attention_replica import NAMES as ATTENTION
    from fault_injection.b3.service_tp_replica import NAMES as SUM
    if variant in (*TEXT,*CACHE,*LOCAL,*HEAD,*ATTENTION,*SUM):
        from .paired_text import cycle as text_cycle
        require(weight_layers is None,'TEXT_SCOPE')
        return text_cycle(doc,apis,permit,variant,public,program,owners)
    contract=next((item for item in plan()[1]['contracts'] if item['name']==variant),None)
    tag='dcat-' if program=='dcat' else 'cfe-'
    label=tag+public.split('.')[-1]
    layered=stack_scope(apis,variant)
    records=[r['sites'].get(variant,{}) for r in apis[0]['sites']]
    if combined is None:
        paired=[('binding' in s and ('qsa' in s or 'expert' in s)) or 'excluded_pairs' in s for s in records]
    else:
        from .paired_combined import _roles
        required=_roles(combined.plan)
        paired=['binding' in s and {k for k in ('qsa','expert') if k in s}==required for s in records]
    require((not any(paired) and combined is None) or
            (len(paired)==len(owners.members) and all(paired) and combined is not None),
            'PAIRED_COMBINED_BINDING_REQUIRED')
    if combined is not None:
        from . import paired_combined
        require(weight_layers is None and contract is not None and contract['public']==public
                and combined.row['internal']==variant and combined.view==apis[0]
                and combined.grant==permit and not layered,'PAIRED_COMBINED_SCOPE')
        result=paired_combined.cycle(doc,combined,program,owners)
    elif variant in ROUTE_NAMES or layered:
        require(weight_layers is None and len(owners.members)==4
                and tuple(map(len,owners.tp))==(2,2),'PAIRED_ROUTE_SCOPE')
        if layered:
            require(contract is not None and contract['public']==public,'PAIRED_STACK_CONTRACT')
            target=contract
        else:
            from .ep_route_review import descriptions
            require(contract is None,'PAIRED_ROUTE_SCOPE')
            _,routes=descriptions()
            target,=[c for c in routes if c['name']==variant and c['public']==public]
        from .paired_routes import replay_entry,check_requests,check_active
        result=grouped_cycle(doc,apis,permit,target,program=='dcatpfi-registry',owners=owners,layered=layered)
        for phase in ('before','after-base'):
            audit(doc(label+'-'+phase),apis)
        check_active(doc(label+'-before-clean'),apis[0],doc(label+'-open')['active_key'])
        result['requests']=check_requests(doc,label,name=variant)
        if layered and contract['mode']=='shared_int8':
            from .paired_routes import shared_result
            result['matched_effect']=shared_result(doc,label,result)
        result['commands']=replay_entry(doc,apis[0],permit,variant,public,program,len(result['waves']))
    elif contract is not None:
        require(contract['public']==public and bool(weight_layers)==(contract['mode']=='weight'),
                'PAIRED_WEIGHT_SELECTION')
        result=projection_cycle(doc,apis,permit,contract,program=='dcatpfi-registry',
                                capacity=True,barriers=True,replica_owners=owners,
                                weight_layers=weight_layers)
        from .replica_projection_review import replica_readers
        workers=apis[0]['identity']
        sites=doc(label+'-open')['evidence']['discovery']
        dispatch=sites[str(owners.members[0])]['dispatch']
        last=doc(label+'-query-'+str(len(result['waves'])-1))
        result['replica_readers']=replica_readers(result,workers,dispatch,last,owners=owners)
    else:
        from fault_injection.b3.service_catalogue import PATCH_NAMES
        require(variant in PATCH_NAMES and weight_layers is None,'PAIRED_REVIEW_SCOPE')
        result=review_cycle(doc,label,apis,permit,variant,public,program)
    for stage in ('idle','final'):
        audit(doc(label+'-'+stage),apis)
    return result


def review(doc,*,run,installed,expected,public,variant,weight_layers=None,combined=None):
    """Keep dual-entry, physical coverage and qualification as separate facts."""
    from fault_injection.b3.service_snapshot_ownership import Owners
    apis=doc('startup')
    census=startup(apis,run=run,installed=installed,expected=expected)
    owners=Owners.bind(census,apis[0]['identity'])
    permit=doc('permit-scope')
    from fault_injection.b3.service_expert_binding import ROUTE_NAMES
    expert=variant in ROUTE_NAMES or stack_scope(apis,variant)
    if expert:
        check_route_permit(apis,census,variant,permit,wire=grant_bytes(doc))
    cycles=[cycle(doc,apis,permit,variant=variant,public=public,program=program,
                  owners=owners,weight_layers=weight_layers,combined=combined)
            for program in ('dcat','dcatpfi-registry')]
    from fault_injection.b3.service_text_replica import NAMES as TEXT
    from fault_injection.b3.service_cache_replica import NAMES as CACHE
    from fault_injection.b3.service_local_roles import NAMES as LOCAL
    from fault_injection.b3.service_head_replica import NAMES as HEAD
    from fault_injection.b3.service_attention_replica import NAMES as ATTENTION
    from fault_injection.b3.service_tp_replica import NAMES as SUM
    if expert or variant in (*TEXT,*CACHE,*LOCAL,*HEAD,*ATTENTION,*SUM):
        first,second=(step['requests'] for step in cycles)
        require(first['request_sha256']==second['request_sha256'] and not
                set(first['response_ids']).intersection(second['response_ids']),'PAIRED_REUSED_RESPONSE')
    require(len({x['generation'] for x in cycles})==2
            and len({op for x in cycles for op in x['operation']})==4,'PAIRED_REUSED_OPERATION')
    evidence={}
    if variant in HEAD:
        from .paired_head import dual_evidence,layout
        evidence['vocabulary']=dict(dual_evidence(variant,cycles,owners.tp),
            groups=layout(variant,[s['sites'][variant] for s in apis[0]['sites']],owners.tp))
    return dict(run=run,implementation=installed,tp=census['tp'],ep=census['ep'],cycles=cycles,**evidence,
                effective_async=census['async_scheduling'],qualification_granted=False,
                field_elf_proven=False,mechanism_grade=None)
