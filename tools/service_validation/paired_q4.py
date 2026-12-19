"""Offline checks for the Qwen4 8181-derived dedicated instance.

Do not launch a service, issue a permit or send any RPC. The old dual-card
trial remains a separate, sealed workload. This path uses the actual engine,
TP, DP and EP groups and replays each CLI's receipts separately.
"""
from .dedicated_review import check_members, require, review_cycle


def arguments(model,port):
    """Arguments for parsing inside a reference image, without any model load."""
    from dcatpfi_tools.service_dedicated_gate import ANOMALY,ENTRY
    require(type(port) is int and 0<port<65536 and port not in (8181,8182),'PRIVATE_PORT')
    return ['serve',model,'--host','127.0.0.1','--port',str(port),
            '--served-model-name','Qwen4-35B-A3B','--api-server-count','1',
            '--trust-remote-code','--enable-prefix-caching','--enable-expert-parallel',
            '--max-num-seqs','32','--max-model-len','1048576','--max-num-batched-tokens','4096',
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
            and options.middleware==[ANOMALY,ENTRY],'PAIRED_INGRESS')
    require(cfg.enforce_eager is cfg.enable_prefix_caching is cfg.enable_expert_parallel is True
            and cfg.tensor_parallel_size==cfg.data_parallel_size==cfg.data_parallel_size_local==2
            and cfg.pipeline_parallel_size==cfg.decode_context_parallel_size==
                cfg.prefill_context_parallel_size==1 and cfg.enable_dbo is False
            and cfg.speculative_config is None and cfg.max_num_seqs==32
            and cfg.max_num_batched_tokens==4096 and cfg.max_model_len==1048576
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
    for identity in first['identity']:
        checked_replica(identity,('q4',2))
        runtime=identity['runtime']
        require(identity['software']['sha256']==installed and
                all(type(runtime[k]) is int and runtime[k]==expected[k] for k in
                    ('capacity','max_model_len','max_batched_tokens')) and
                (expected['asynchronous'] is None or runtime['asynchronous'] is expected['asynchronous']),
                'PAIRED_EFFECTIVE')
    return census


def audit(status,apis):
    """No active binding across *all* Workers from the pinned generation."""
    view=apis[0]
    boots=[x['boot'] for x in view['identity']]
    require(status['exit_code']==0 and status['active_key'] is None
            and status['service']==view['frontend']['run'] and status['inflight']==0
            and status['identity']==view['identity'],'PAIRED_BUSY')
    check_members(status['ranks'],view['members'],boots)
    require(all(row['value']['owner'] is None and row['value']['report']==dict(idle=True,pins=0)
                for row in status['ranks']),'PAIRED_IDLE')


def review(doc,*,run,installed,expected,public,variant,projection):
    """Review two independent sequences in one instance. Never confer qualification."""
    from dcatpfi_tools.b3_public_names import service_public_names
    apis=doc('startup')
    census=startup(apis,run=run,installed=installed,expected=expected)
    require(type(projection) is bool and service_public_names()[public]['internal_name']==variant,
            'PAIRED_PUBLIC')
    permit=doc('permit-scope')
    cycles=[]
    for program,tag in (('dcat','dcat-'),('dcatpfi-registry','cfe-')):
        label=tag+public.split('.')[-1]
        result=review_cycle(doc,label,apis,permit,variant,public,program,
                            producers=projection,replicated=projection)
        for stage in ('idle','final'):
            audit(doc(label+'-'+stage),apis)
        cycles.append(result)
    generations=[x['generation'] for x in cycles]
    require(len(set(generations))==2 and len(set(op for x in cycles for op in x['operation']))==4,
            'PAIRED_REUSED_OPERATION')
    return dict(run=run,implementation=installed,tp=census['tp'],ep=census['ep'],cycles=cycles,
                effective_async=census['async_scheduling'],qualification_granted=False,
                field_elf_proven=False,mechanism_grade=None)
