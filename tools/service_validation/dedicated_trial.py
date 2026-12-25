"""Exercise installed dcat and registry on one isolated image workload."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess as sp
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import replica_cold as cold
import visual_cases as cases
from visual_discovery import BASE, OUT, save, COMMAND as SINGLE, V41, image_span
from replica_resources import attest, snapshot_exit
from dcatpfi_tools.service_socket import call
from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.records import section
from fault_injection.b3.service_catalogue import PATCH_NAMES, TP_NAME, ADDRESS_NAME

require=cases.require
PROFILE=json.loads(Path('/trial/profile.json').read_bytes())
ROUNDING=PROFILE.get('measurement')=='projection-shared-rounding-v1'
FIXED=PROFILE.get('measurement') in ('projection-fixed-scale-v1','projection-w13-fixed-check-v1')
GATE_GAIN=PROFILE.get('measurement')=='projection-gate-gain-v1'
NUMERIC=GATE_GAIN or ROUNDING or FIXED or PROFILE.get('measurement')=='projection-numeric-v1'
TP_SUM=PROFILE.get('protocol')=='tp-sum'
TP_HEAD=PROFILE.get('protocol')=='q4-tp-head'
require(TP_HEAD==(os.environ.get('DCAT_DEDICATED_TASK')=='q4-tp-head'),'HEAD_TASK')
if TP_HEAD:
    from fault_injection.b3.service_head_replica import NAMES as HEAD_NAMES
    require(not V41 and PROFILE==dict(model='q4',operation='dedicated-visual',
            protocol='q4-tp-head',api_count=1),'HEAD_PROFILE')
ADDRESS=PROFILE.get('protocol')=='kv-address'
require(ADDRESS==(os.environ.get('DCAT_DEDICATED_TASK')=='kv-address'),'ADDRESS_TASK')
RELOAD=PROFILE.get('protocol')=='projection-reload'
READ_EDGES=PROFILE.get('protocol')=='qsa-readers'
PREDECESSOR=READ_EDGES and PROFILE.get('exercise')==cases.QSA_PREDECESSOR
BOUNDARY=PROFILE.get('protocol')=='qsa-boundary'
ACTIVATION=PROFILE.get('protocol')=='q4-grouped-activation'
GROUP_REFERENCE=PROFILE.get('protocol')=='q4-grouped-reference'
EP_W13=PROFILE.get('protocol')=='q4-ep-w13-snapshots'
EP_SHARED=PROFILE.get('protocol')=='q4-ep-shared'
EP_STACK=PROFILE.get('protocol')=='q4-ep-stack'
COMBINED=PROFILE.get('protocol')=='q4-combined'
EDGE_DELTA=PROFILE.get('exercise')==cases.EDGE_DELTA
DELTA=PROFILE.get('exercise')==cases.QUANT_DELTA
TEXT_DELTA=PROFILE.get('exercise')==cases.TEXT_DELTA
CACHE_DELTA=PROFILE.get('exercise')==cases.CACHE_DELTA
ROUTE_DELTA=PROFILE.get('exercise')==cases.ROUTE_DELTA
TAIL_DELTA=PROFILE.get('exercise')==cases.TAIL_DELTA
ROLES_DELTA=PROFILE.get('exercise')==cases.ROLES_DELTA
VISUAL_DELTA=PROFILE.get('exercise')==cases.VISUAL_DELTA
ATTENTION_DELTA=PROFILE.get('exercise')==cases.ATTENTION_DELTA
LOCAL_DELTA=cases.ATTENTION_DELTA_NAMES if ATTENTION_DELTA else cases.ROLES_DELTA_NAMES if ROLES_DELTA else cases.TAIL_DELTA_NAMES if TAIL_DELTA else cases.CACHE_DELTA_NAMES if CACHE_DELTA else cases.TEXT_DELTA_NAMES if TEXT_DELTA else ()
BOUND=EDGE_DELTA or bool(LOCAL_DELTA) or VISUAL_DELTA or ROUTE_DELTA or DELTA or PROFILE.get('exercise')==cases.BOUND_CYCLES
require(not BOUND or COMBINED and 'DCAT_DEDICATED_TASK' not in os.environ,'BOUND_TASK')
from fault_injection.b3.service_model_manifest import service as model_service, check_members
RELEASE=model_service(check_request=True)
require((RELEASE is not None)==Path('/trial/q4.model.json').exists() and
        (RELEASE is None or BOUND),'MODEL_RELEASE_SCOPE')
require(not (EDGE_DELTA or VISUAL_DELTA or ROUTE_DELTA or DELTA or LOCAL_DELTA) or RELEASE is not None,'DELTA_RELEASE_REQUIRED')
NORM='b3.row18.norm_output' if RELEASE else ''
if RELEASE:
    from fault_injection.b3 import service_text_replica as local_text
    from fault_injection.b3 import service_cache_replica as local_cache
    from fault_injection.b3 import service_local_roles as local_roles
    from fault_injection.b3 import service_attention_replica as local_attention
    from dcatpfi_tools.service_dedicated_worker import selected_local,selected_route
SOAK=PROFILE.get('exercise')==cases.SATURATION_SOAK
EP_ALL=EP_STACK or PROFILE.get('protocol')=='q4-ep-all'
EP_PREVIOUS=PROFILE.get('protocol')=='q4-ep-previous'
EP_ROUTES=ROUTE_DELTA or PROFILE.get('protocol')=='q4-ep-routes'
ROUTE_WAVES='route_waves' in PROFILE
ROUTE_CONTROL='route_control' in PROFILE
require(not ROUTE_DELTA or ROUTE_WAVES and not ROUTE_CONTROL,'ROUTE_DELTA_WAVES')
if ROUTE_CONTROL:
    require(ROUTE_WAVES and PROFILE['route_control']=='no-grant.1','ROUTE_CONTROL')
if ROUTE_WAVES:
    require(EP_ROUTES and PROFILE['route_waves']==cases.ROUTE_WAVES and not NUMERIC,'ROUTE_SCHEDULE')
EP_PACKETS=EP_ROUTES or EP_PREVIOUS or EP_ALL or EP_SHARED or PROFILE.get('protocol')=='q4-ep-inputs'
DP_EXPERT=EP_PACKETS or EP_W13 or COMBINED
DP_SCALES=PROFILE.get('protocol')=='q4-dp-scales'
DP_PERSISTENT=PROFILE.get('protocol')=='q4-dp-persistent'
DP_QUERIES=DP_PERSISTENT or DP_SCALES or PROFILE.get('protocol')=='q4-dp-queries'
W13=EP_W13 or PROFILE.get('protocol')=='q4-w13-snapshots'
GROUPED=EP_PACKETS or W13 or GROUP_REFERENCE or ACTIVATION or PROFILE.get('protocol')=='q4-grouped-scale'
SHARED_SNAPSHOTS=PROFILE.get('protocol')=='v41-shared-snapshots'
SNAPSHOTS=DP_PERSISTENT or DP_SCALES or W13 or SHARED_SNAPSHOTS or PROFILE.get('protocol') in ('qsa-snapshots','v41-snapshots')
SHARED_REFERENCE=PROFILE.get('protocol')=='v41-shared-reference'
SHARED_INPUTS=PROFILE.get('protocol') in ('v41-shared-inputs','v41-batched-shared')
ROUTED_BATCH=PROFILE.get('protocol')=='v41-batched-routed'
EP_INPUTS=ROUTED_BATCH or PROFILE.get('protocol')=='v41-ep-inputs'
V41_BATCH=ROUTED_BATCH or PROFILE.get('protocol') in ('v41-batched-queries','v41-batched-shared')
V41_QUERIES=V41_BATCH or EP_INPUTS or SHARED_INPUTS or SHARED_REFERENCE or SHARED_SNAPSHOTS or PROFILE.get('protocol') in ('v41-queries','v41-snapshots')
PRODUCERS=COMBINED or DP_QUERIES or SNAPSHOTS or V41_QUERIES or GROUPED or BOUNDARY or READ_EDGES or PROFILE.get('protocol')=='qsa-production'
TP2=TP_HEAD or TP_SUM or ADDRESS or RELOAD or (PRODUCERS and not (DP_EXPERT or DP_QUERIES))
PRODUCTION_NAMES=HEAD_NAMES if TP_HEAD else ()
require(PRODUCERS==(BOUND or os.environ.get('DCAT_DEDICATED_TASK') in ('qsa-snapshots','v41-snapshots','v41-queries','v41-batched-queries','v41-batched-shared','v41-shared-reference','v41-shared-snapshots','v41-shared-inputs','v41-ep-inputs','v41-batched-routed','qsa-production','qsa-readers','qsa-boundary','q4-grouped-scale','q4-grouped-activation','q4-grouped-reference','q4-w13-snapshots','q4-ep-w13-snapshots','q4-ep-inputs','q4-ep-shared','q4-ep-all','q4-ep-previous','q4-ep-routes','q4-dp-queries','q4-ep-stack','q4-dp-scales','q4-dp-persistent','q4-combined')),'PRODUCER_ENV')
if PRODUCERS:
    if COMBINED:
        import combined_trial
        from dcatpfi_tools.service_combined import saturation
        require((SOAK or BOUND) and not V41 and not NUMERIC,'COMBINED_EXERCISE')
        if BOUND:
            from dcatpfi_tools.service_combined import names
            PRODUCTION_NAMES=names()
        else:
            PRODUCTION_NAMES=(saturation(),)
        FILTER={}
    elif EP_PACKETS:
        from fault_injection.b3.service_expert_binding import EP_INPUTS as PRODUCTION_NAMES,EP_FILTER as FILTER
        from fault_injection.b3.service_expert_binding import EP_SHARED as SHARED_NAMES
        if EP_ROUTES:
            from fault_injection.b3.service_expert_binding import ROUTE_NAMES as PRODUCTION_NAMES,FILTER
        elif EP_PREVIOUS:
            from fault_injection.b3.service_expert_binding import EP_PREVIOUS as PRODUCTION_NAMES
        elif EP_ALL:
            from fault_injection.b3.service_expert_binding import EP_ALL as PRODUCTION_NAMES
            if EP_STACK:
                from fault_injection.b3.service_expert_binding import FILTER
        elif EP_SHARED:
            PRODUCTION_NAMES=SHARED_NAMES
    elif W13:
        from fault_injection.b3.service_expert_binding import W13_FILTER as FILTER, verify_group, PERSISTENT
        PRODUCTION_NAMES=PERSISTENT
    elif EP_INPUTS:
        from dcatpfi_tools.service_ep_inputs import BATCHED,NAMES,FILTER,verify_group
        PRODUCTION_NAMES=BATCHED if ROUTED_BATCH else NAMES
    elif SHARED_INPUTS:
        from fault_injection.b3.service_shared_inputs import BATCHED,NAMES,FILTER,verify_group
        PRODUCTION_NAMES=BATCHED if V41_BATCH else NAMES
    elif SHARED_SNAPSHOTS:
        from fault_injection.b3.service_shared_prebound import FILTER,verify_group
    elif V41_QUERIES:
        from fault_injection.b3.service_v41_prebound import BATCHED,NAMES,FILTER,verify_group
        PRODUCTION_NAMES=BATCHED if V41_BATCH else NAMES
    elif GROUPED:
        from fault_injection.b3.service_expert_binding import NAMES,ACTIVATIONS,FILTER,verify_group
        PRODUCTION_NAMES=ACTIVATIONS if ACTIVATION else NAMES
    else:
        from fault_injection.b3.service_qsa_prebound import NAMES,READERS,FILTER,verify_group
        PRODUCTION_NAMES=NAMES+READERS if BOUNDARY or DP_QUERIES else READERS if READ_EDGES else NAMES
    if READ_EDGES:
        from fault_injection.b3.service_catalogue import SCALE_PREDECESSOR
        PRODUCTION_NAMES=READERS+(SCALE_PREDECESSOR,)
    if DP_SCALES:
        from fault_injection.b3.service_qsa_replicas import SCALES as PRODUCTION_NAMES
    elif SNAPSHOTS and not W13:
        from fault_injection.b3.service_qsa_prebound import PERSISTENT
        PRODUCTION_NAMES=PERSISTENT
    expected=dict(model='v41' if V41 else 'q4',operation='dedicated-visual',
                  protocol='q4-combined' if BOUND else os.environ['DCAT_DEDICATED_TASK'])
    if not V41:
        expected['api_count']=1
    if DP_PERSISTENT:
        from fault_injection.b3.service_qsa_replicas import WEIGHTS,weight_filter,weight_subset
        WEIGHT_LAYERS=weight_subset(PROFILE['weight_layers'])
        expected['weight_layers']=os.environ['DCAT_DP_WEIGHT_LAYERS']
    if ROUTE_WAVES:
        expected['route_waves']=cases.ROUTE_WAVES
        if ROUTE_CONTROL:
            expected['route_control']='no-grant.1'
    if 'exercise' in PROFILE:
        require(PREDECESSOR or COMBINED or EP_STACK or PROFILE['protocol']=='q4-dp-queries' and not NUMERIC or
                V41_BATCH and (SHARED_INPUTS or ROUTED_BATCH),'DIRECT_PROFILE')
        expected['exercise']=PROFILE['exercise']
    if NUMERIC:
        expected['measurement']=PROFILE['measurement']
    require(V41==V41_QUERIES and PROFILE==expected,'PRODUCER_PROFILE')
require(RELOAD==(os.environ.get('DCAT_DEDICATED_TASK')=='projection-reload'),'RELOAD_ENV')
if RELOAD:
    expected=dict(model='q4',operation='dedicated-visual',protocol='projection-reload',api_count=1)
    require(not V41 and PROFILE in (expected,dict(expected,diagnostic='kernel-phases-v2')),'RELOAD_PROFILE')
TP_LONG=PROFILE.get('continuity')==cases.TP_CONTINUITY
require(not TP_LONG or TP_SUM and not V41 and 'measurement' not in PROFILE,'TP_CONTINUITY_PROFILE')
TRACE=PROFILE.get('measurement')=='tp-profiler'
require(not TRACE or TP_SUM,'TP_MEASUREMENT')
require(TP_SUM==(os.environ.get('DCAT_DEDICATED_TASK')=='tp-sum'),'TASK')
TEXT_TASKS=('q4-dp-cache','q4-dp-text','q4-dp-roles','q4-dp-attention')
DP_ATTENTION=PROFILE.get('protocol')=='q4-dp-attention'
DP_CACHE=PROFILE.get('protocol')=='q4-dp-cache'
DP_ROLES=PROFILE.get('protocol')=='q4-dp-roles'
DP_TEXT=PROFILE.get('protocol') in TEXT_TASKS
TEXT_LENGTH=8 if DP_CACHE or CACHE_DELTA or TAIL_DELTA else 4
require(DP_TEXT==(os.environ.get('DCAT_DEDICATED_TASK') in TEXT_TASKS)
        and (not DP_TEXT or PROFILE['protocol']==os.environ.get('DCAT_DEDICATED_TASK')),'TEXT_TASK')
TEXT_CONTROL='text_control' in PROFILE
require(not TEXT_CONTROL or DP_TEXT and PROFILE['protocol'] in ('q4-dp-text','q4-dp-attention')
        and PROFILE['text_control']=='no-grant.1','TEXT_NO_GRANT')
if DP_TEXT:
    if DP_ROLES:
        from fault_injection.b3 import service_local_roles as local_text
    elif DP_ATTENTION:
        from fault_injection.b3 import service_attention_replica as local_text
    elif DP_CACHE:
        from fault_injection.b3 import service_cache_replica as local_text
    else:
        from fault_injection.b3 import service_text_replica as local_text
    TEXT_NAMES=local_text.NAMES
    expected_text=dict(model='q4',operation='dedicated-visual',protocol=PROFILE['protocol'],api_count=1)
    if TEXT_CONTROL:
        expected_text['text_control']='no-grant.1'
    require(not V41 and (PROFILE==expected_text or not TEXT_CONTROL and 'exercise' in PROFILE
            and cases.norm_only_profile(PROFILE)),'TEXT_PROFILE')
    PRODUCTION_NAMES=tuple(sorted(TEXT_NAMES,key=lambda n:int(n.split('.')[1][3:])))
API_COUNT=PROFILE.get('api_count')
require(API_COUNT is None or (not V41 and type(API_COUNT) is int and API_COUNT in (1,2)),
        'SEALED_API_COUNT')
API_ARGS=[] if API_COUNT is None else ['--api-server-count',str(API_COUNT)]
# The dedicated V1 diagnostic must leave time for both Workers to exit.
# The outer guard and the tester's 100 second exit wait remain unchanged.
FFN_SAMPLE=NUMERIC and PROFILE.get('protocol') in ('v41-batched-shared','v41-batched-routed')
EXIT_PROOF=snapshot_exit(PROFILE,V41,os.environ.get('VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS'))
WAIT_V1=ROUNDING or FFN_SAMPLE or (FIXED and V41) or bool(EXIT_PROOF)
EXIT_ARGS=['--shutdown-timeout','40'] if WAIT_V1 else []
COMMAND=(SINGLE if V41 or TP2 else cold.COMMAND)[:-4]+API_ARGS+EXIT_ARGS+['--worker-extension-cls','dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
                          '--middleware','dcatpfi_tools.service_dedicated.Middleware']
PUBLIC={v['internal_name']:k for k,v in service_public_names().items() if v['internal_name'] in (*PATCH_NAMES,TP_NAME,ADDRESS_NAME,*PRODUCTION_NAMES)}
ORDER=list(PRODUCTION_NAMES) if PRODUCERS or DP_TEXT or TP_HEAD else [] if RELOAD else [ADDRESS_NAME] if ADDRESS else [TP_NAME] if TP_SUM else [PATCH_NAMES[i] for i in ((2,3) if V41 else (2,0,1,3))]
PATCH_PUBLIC={k:v for k,v in PUBLIC.items() if k in PATCH_NAMES}
PUBLIC={k:v for k,v in PUBLIC.items() if k in ORDER}
# Qwen4 scoped runs preserve the ordinary requests, changing only the grant selection.
DIRECT='exercise' in PROFILE and V41_BATCH
EXERCISES=cases.direct_targets(PROFILE['protocol'],ORDER,PROFILE['exercise']) if 'exercise' in PROFILE else ORDER
if NUMERIC:
    from dcatpfi_tools.service_projection_measurement import select
    from fault_injection.b3.service_catalogue import CONTRACTS
    EXERCISES=select(PROFILE,os.environ['DCAT_DEDICATED_TASK'],CONTRACTS)
    require(set(EXERCISES)<=set(ORDER),'MEASURE_SCOPE')
DECLARED_TEXT=({n:k for k,v in service_public_names(model='q4').items()
                if selected_local(n:=v['internal_name']) not in (None,'visual')}
               if RELEASE else {})
DECLARED_ROUTES=({n:k for k,v in service_public_names().items() if selected_route(n:=v['internal_name'])}
                 if RELEASE else {})
DECLARED_VISUAL={n for n in PATCH_NAMES if RELEASE and selected_local(n)=='visual'}
if RELEASE:
    require(DECLARED_VISUAL==set(PATCH_NAMES),'PATCH_RELEASE_ORDER')
    require(set(DECLARED_ROUTES)==set(cases.ROUTE_DELTA_NAMES),'ROUTE_RELEASE_ORDER')
    require(set(DECLARED_TEXT)=={NORM,*cases.TEXT_DELTA_NAMES,*cases.CACHE_DELTA_NAMES,*cases.TAIL_DELTA_NAMES,*cases.ROLES_DELTA_NAMES,*cases.ATTENTION_DELTA_NAMES}
            and tuple(local_attention.NAMES)==cases.ATTENTION_DELTA_NAMES
            and set(local_roles.NAMES)==set(cases.ROLES_DELTA_NAMES)
            and tuple(local_cache.DECLARED)==cases.CACHE_DELTA_NAMES+cases.TAIL_DELTA_NAMES,'TEXT_RELEASE_ORDER')
if RELEASE and not (EDGE_DELTA or VISUAL_DELTA or ROUTE_DELTA or DELTA or LOCAL_DELTA):
    require(tuple(EXERCISES)==cases.BOUND_NAMES and NORM in local_text.NAMES,'MODEL_RELEASE_ORDER')
    EXERCISES=[EXERCISES[0],NORM,*EXERCISES[1:]]
RUN=secrets.token_hex(16)
ROOT=Path('/tmp')/RUN
SOCKET=ROOT/'control.sock'


def paired_control():
    if DP_TEXT or RELOAD or PRODUCERS or TP_HEAD:
        return False
    profile=json.loads(Path('/trial/profile.json').read_bytes())
    if ADDRESS:
        expected=dict(model='v41' if V41 else 'q4',operation='dedicated-visual',protocol='kv-address')
        if not V41:
            expected['api_count']=1
        require(profile==expected,'ADDRESS_PROFILE')
        return False
    if TP_SUM:
        expected=dict(model='v41' if V41 else 'q4',operation='dedicated-visual',protocol='tp-sum')
        if not V41:
            expected['api_count']=1
        if TRACE:
            expected['measurement']='tp-profiler'
        if TP_LONG:
            expected['continuity']=cases.TP_CONTINUITY
        require(profile==expected,'TP_PROFILE')
        return False
    require(profile.get('protocol') in (None,'paired-control'),'PROTOCOL')
    require(V41 or os.environ.get('DCAT_DEDICATED_TASK')=='visual','VISUAL_TASK')
    if 'protocol' not in profile:
        return False
    require(not V41 and profile==dict(model='q4',operation='dedicated-visual',
                                    protocol='paired-control'),'CONTROL_SCOPE')
    return True


def initialize():
    require(not os.environ.get('DCAT_TP_PROFILE') and not os.environ.get('DCAT_QUANT_SAMPLE'),
            'INHERITED_PROFILE')
    if TP_HEAD:
        os.environ['DCAT_HEAD_DELIVERY_SAMPLE']='1'
    if PREDECESSOR:
        os.environ['DCAT_QSA_OBSERVER']='scale-edge-msprobe.1'
    if COMBINED or PROFILE.get('protocol')=='q4-dp-queries':
        os.environ['DCAT_QSA_AXIS']='acceptance'
    if DP_EXPERT:
        os.environ['DCAT_EP_DETAIL']='acceptance'
    if NUMERIC:
        os.environ['DCAT_QUANT_SAMPLE']='isolated'
    if TRACE:
        os.environ['DCAT_TP_PROFILE']='isolated'
    ROOT.mkdir(mode=0o700)
    (ROOT/'lease').touch(exist_ok=False)
    os.environ.update(DCAT_DISCOVERY_RUN_ID=RUN,DCAT_TESTER_KEY=secrets.token_hex(32),
                      DCAT_SERVICE_SOCKET=str(SOCKET),DCAT_SERVICE_TRIAL_FILE=str(ROOT/'permit.json'),
                      DCAT_B3_OPERATIONS=str(OUT/'operations'))
    if not V41:
        save('shared-memory',attest(os.statvfs('/dev/shm')))
    require(not os.environ.get('PYTHONHOME') and not os.environ.get('DCAT_SERVICE_ENABLED')
            and not os.environ.get('DCAT_SERVICE_MEASURE') and not os.environ.get('LD_PRELOAD')
            and len(PUBLIC)==len(ORDER)==(len(PRODUCTION_NAMES) if PRODUCERS or DP_TEXT or TP_HEAD else 0 if RELOAD else 1 if TP_SUM or ADDRESS else 2 if V41 else 4),'RUNTIME')


def check():
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from dcatpfi_tools import service_dedicated as dp
    from dcatpfi_tools.service_dedicated_worker import DedicatedWorker
    from dcatpfi_tools.service_dedicated_gate import lease
    from fault_injection.b3.service_worker import software
    require(not list(Path('/dev').glob('davinci*')), 'PREFLIGHT_DEVICE')
    parser=FlexibleArgumentParser()
    cli=ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args=parser.parse_args(COMMAND[1:])
    cli.validate(args)
    if API_COUNT is not None:
        require(args.api_server_count==API_COUNT,'CLI_API_COUNT')
    args.model=args.model_tag
    cfg=AsyncEngineArgs.from_cli_args(args)
    if EXIT_PROOF:
        require(V41 and SNAPSHOTS and not NUMERIC and not V41_BATCH and cfg.shutdown_timeout==40
                and len(EXERCISES)==2,'SNAPSHOT_EXIT_PROFILE')
    elif WAIT_V1:
        require(V41 and V41_BATCH and cfg.shutdown_timeout==40 and len(EXERCISES)==(1 if ROUNDING or GATE_GAIN else 2 if FIXED else 3),
                'MEASUREMENT_EXIT_PROFILE')
    require(dp.environment()==ROOT and not SOCKET.exists(),'ISOLATION')
    require(cfg.async_scheduling is (not V41) and cfg.enable_prefix_caching is (not V41)
            and cfg.max_num_seqs==(1 if V41 and not V41_BATCH else 8) and cfg.enable_expert_parallel is (V41 or not TP2)
            and cfg.tensor_parallel_size==(2 if V41 or TP2 else 1) and cfg.enforce_eager
            and not cfg.skip_tokenizer_init and not cfg.language_model_only,'CONFIG')
    sources=dp.validate(args)
    if EP_PACKETS or COMBINED:
        from dcatpfi_tools.service_ep_temporary import PacketSession
        from fault_injection.b3.service_expert_join import packets
        if EP_STACK or COMBINED:
            from fault_injection.b3.service_expert_layers import layer_packets
            from dcatpfi_tools.service_ep_temporary import LayerSession
            require(dp.ep_layers() and callable(layer_packets) and LayerSession.layer_scope,'EP_STACK_PREFLIGHT')
        require(callable(PacketSession.attach) and callable(packets),'EP_PACKET_PREFLIGHT')
    if DP_TEXT or DP_QUERIES or COMBINED:
        from fault_injection.b3.service_qsa_replicas import RUNNERS, verify_sites
        from importlib.util import find_spec
        def source_sha(module):
            root,*rest=module.split('.')
            base,=find_spec(root).submodule_search_locations
            path=Path(base,*rest)
            candidates=[f for f in (path.with_suffix('.py'),path/'__init__.py') if f.is_file()]
            require(len(candidates)==1,'SOURCE_FILE:'+module)
            return hashlib.sha256(candidates[0].read_bytes()).hexdigest()
        require(dp.dp_scales()==DP_SCALES and dp.dp_persistent()==DP_PERSISTENT and
                dp.snapshot_task()==(DP_SCALES or DP_PERSISTENT),'DP_SNAPSHOT_MODE')
        require(cfg.data_parallel_size==cfg.data_parallel_size_local==2 and API_COUNT==1
                and callable(verify_sites),'DP_QUERY_PREFLIGHT')
        # Preserve historical checks for adapters that still require them.
        # New QSA and text adapters check the actual Runner at binding.
        text_contract = (DP_TEXT and (
            (PROFILE['protocol']=='q4-dp-text' and hasattr(local_text.text,'TEXT_INTERFACE'))
            or ((DP_ATTENTION or DP_ROLES or DP_CACHE)
                and hasattr(getattr(local_text,'roles',None),'axis_review'))))
        if DP_TEXT and not text_contract or DP_SCALES or DP_PERSISTENT:
            require(all(source_sha(m)==s for m,_,s in RUNNERS),'DP_QUERY_PREFLIGHT')
    if DP_TEXT:
        from fault_injection.b3 import service_text as text
        if DP_ROLES:
            gate=local_text.gate
            deps={**local_text.sampler.SOURCES['q4'],**local_text.mlp.Q4_SOURCES,
                  gate.SHARED:gate.SHARED_HASH['q4'],gate.MOE:gate.SOURCES['q4'][gate.MOE],
                  gate.ACTIVATION:gate.ACTIVATION_HASH}
        elif DP_ATTENTION:
            deps={k:v for name in local_text.NAMES for k,v in local_text.sources(name).items()}
        else:
            deps=({**text.COMMON,**local_text.kv.SOURCES,**local_text.gdn.SOURCES} if DP_CACHE
                  else {**text.COMMON,**text.NORM_DEPS})
        require(dp.dp_text() and dp.local_adapter() is local_text and set(dp.scope())==set(ORDER)==set(PUBLIC)
                and callable(local_text.verify_sites) and (DP_CACHE or DP_ROLES or DP_ATTENTION or cfg.max_model_len>=4200)
                and (DP_ROLES or text_contract or source_sha(text.QSA) in text.PATHS),'TEXT_SOURCES')
        if text_contract:
            # No permission from local files. Both engines must later supply
            # the full interface, head partitions and live consumer bindings.
            lookup=local_text.Inventory.target if DP_ATTENTION or DP_ROLES else local_text.Inventory.current
            require(callable(text.dispatch) and callable(lookup),'TEXT_INTERFACE')
            try:
                qsa_sha=source_sha(text.QSA)
            except (OSError,ValueError,AttributeError,ImportError,RuntimeError,TypeError):
                qsa_sha=None
        else:
            qsa_sha=source_sha(text.QSA)
            for k,v in deps.items():
                require(source_sha(k)==v,'TEXT_SOURCE_DRIFT:'+k)
        for index in range(7):
            request=ChatCompletionRequest.model_validate(cases.text_request(index,length=TEXT_LENGTH))
            require(request.return_token_ids and request.max_tokens==TEXT_LENGTH and request.temperature==0,'TEXT_SHORT')
            if DP_ROLES:
                request=ChatCompletionRequest.model_validate(cases.text_request(index,variant=local_text.SAMPLING_NAME))
                require(request.return_token_ids and request.seed==42 and request.max_tokens==4 and
                        request.temperature==(0.0 if index in (2,5) else 0.8),'SAMPLE_TEMPERATURE')
        for index in (() if DP_CACHE or DP_ROLES or DP_ATTENTION else (10,11,12)):
            request=ChatCompletionRequest.model_validate(cases.text_request(index))
            require(request.messages[0]['content'].count(' blue')==4098 and request.return_token_ids,'TEXT_LONG')
        save('text-waves',dict(qsa=qsa_sha,inputs={n:cases.text_hashes(n,length=TEXT_LENGTH) for n in ORDER}))
    if DP_EXPERT:
        from dcatpfi_tools.service_ep_scale import ExpertScaleSession
        from fault_injection.b3.service_expert_join import summarize
        from fault_injection.b3.service_expert_replica import verify
        require(cfg.data_parallel_size==cfg.data_parallel_size_local==2 and API_COUNT==1
                and callable(ExpertScaleSession.attach) and callable(summarize)
                and callable(verify),'EP_PREFLIGHT')
    if PRODUCERS:
        from fault_injection.b3.service_projection_plan import installed
        digest,plan=installed()
        from fault_injection.b3.service_projection_readers import ReaderStep
        units=(*ReaderStep.units,'producer') if BOUNDARY or V41_QUERIES or DP_QUERIES else ReaderStep.units if READ_EDGES else ('producer',)
        if GROUPED:
            units=('producer','borrowed_input') if ACTIVATION else ('consumer_scale',)
        if EP_PACKETS or BOUND:
            units=(*ReaderStep.units,'producer')
        if SHARED_REFERENCE:
            from dcatpfi_tools.service_ep_reference import RoutedReference
            require(callable(RoutedReference.activation) and callable(RoutedReference.evidence),
                    'MISSING_SHARED_CONTROL')
        if GROUP_REFERENCE:
            from fault_injection.b3.service_group_reference import GroupReference
            require(callable(GroupReference.read),'MISSING_READ_CONTROL')
        if SNAPSHOTS:
            from fault_injection.b3.service_projection_snapshots import PersistentStep, STRATEGY
            units=('persistent_scale',) if W13 or DP_SCALES else PersistentStep.units
        if READ_EDGES or BOUND and cases.PREDECESSOR_NAME in ORDER:
            units=(*units,'adjacent_scale')
        reviewed=[x for x in plan['contracts'] if x['unit'] in units]
        if SNAPSHOTS:
            require(all(r['recovery']==STRATEGY for r in reviewed),'SNAPSHOT_STRATEGY')
        if COMBINED:
            from fault_injection.b3.service_combined_session import CombinedSession
            from dcatpfi_tools.service_combined import joined_status
            require(callable(CombinedSession.step) and callable(joined_status),'COMBINED_MANIFEST')
            if BOUND:
                reviewed=combined_trial.contracts(reviewed,ORDER,PUBLIC)
            else:
                reviewed=[r for r in reviewed if r['row']==9]
                require(len(reviewed)==1 and reviewed[0]['mode']=='saturation'
                        and reviewed[0]['recovery']=='release_private'
                        and PUBLIC=={saturation():'quant.saturation'},'COMBINED_MANIFEST')
        elif EP_ROUTES:
            from dcatpfi_tools.service_ep_route_call import RouteLayers
            from dcatpfi_tools.service_ep_route import route_layers
            from fault_injection.b3.service_catalogue import CONTRACTS,describe
            from fault_injection.b3.service_expert_binding import routing_reader
            require(dp.ep_routes() and RouteLayers.axis=='ep_routes.1' and callable(RouteLayers.attach) and callable(route_layers)
                    and set(PUBLIC)==set(ORDER) and len(ORDER)==2,'EP_ROUTE_PREFLIGHT')
            reviewed=[dict(describe(n,'q4'),name=n,route=routing_reader(CONTRACTS[n])) for n in ORDER]
        elif EP_PREVIOUS:
            reviewed=[r for r in reviewed if r['mode']=='previous']
            require(len(reviewed)==1 and reviewed[0]['unit']=='borrowed_input','PREVIOUS_SCOPE')
        elif EP_PACKETS and not EP_ALL:
            from fault_injection.b3.service_catalogue import CONTRACTS
            reviewed=[r for r in reviewed if (CONTRACTS[r['name']].mode=='shared_int8')==EP_SHARED]
        if V41_QUERIES and not SNAPSHOTS and not V41_BATCH:
            from fault_injection.b3.service_catalogue import CONTRACTS
            excluded=[r for r in reviewed if CONTRACTS[r['name']].mode=='shared_int8']
            require(len(excluded)==1 and cfg.max_num_seqs==1,'QUERY_CAPACITY')
            reviewed=[r for r in reviewed if r not in excluded]
            save('query-limit',dict(reason='SERVICE_SINGLE_SEQUENCE',excluded=excluded,
                                    plan_scope=plan['development']['v41_dummy']['scope'],
                                    devices_used=False,qualification_granted=False))
        if RELEASE:
            require(set(dp.scope())=={*ORDER,*DECLARED_TEXT,*DECLARED_ROUTES,*DECLARED_VISUAL} and digest==RELEASE.receipt['digest']
                    and (tuple(EXERCISES)==cases.VISUAL_DELTA_NAMES and set(EXERCISES)==DECLARED_VISUAL==set(PATCH_PUBLIC)
                         if VISUAL_DELTA else tuple(EXERCISES)==cases.ROUTE_DELTA_NAMES if ROUTE_DELTA else
                         tuple(EXERCISES)==LOCAL_DELTA if LOCAL_DELTA else
                         EXERCISES==[cases.PREDECESSOR_NAME] if EDGE_DELTA else
                         tuple(EXERCISES)==cases.QUANT_NAMES if DELTA else set(EXERCISES)<={*ORDER,NORM})
                    and callable(local_text.verify_sites),'MODEL_RELEASE_AXES')
            if ROUTE_DELTA:
                from dcatpfi_tools.service_ep_route_call import RouteLayers
                from dcatpfi_tools.service_ep_route import route_layers
                from fault_injection.b3.service_catalogue import CONTRACTS,describe
                from fault_injection.b3.service_expert_binding import ROUTE_NAMES,routing_reader
                require(ROUTE_NAMES==tuple(EXERCISES) and RouteLayers.axis=='ep_routes.1'
                        and callable(RouteLayers.attach) and callable(route_layers),'DECLARED_ROUTE_PREFLIGHT')
                save('route-scope',[dict(describe(n,'q4'),name=n,route=routing_reader(CONTRACTS[n]))
                                    for n in EXERCISES])
            save('model-release',RELEASE.receipt)
        require(set(dp.scope())-set(DECLARED_TEXT)-set(DECLARED_ROUTES)-DECLARED_VISUAL==set(ORDER)=={x['name'] for x in reviewed}
                and FILTER==({} if COMBINED else dict(module_glob='*.0.mlp.experts.routed_experts.w13_weight_scale' if W13 else
                                           '*.0.mlp.experts.routed_experts' if EP_PACKETS and not (EP_STACK or EP_ROUTES) else
                                           '*.mlp.experts.routed_experts' if GROUPED or EP_INPUTS else
                                           '*.mlp.shared_experts.*' if SHARED_SNAPSHOTS or SHARED_INPUTS else '*.self_attn.*'))
                and not plan['executable'],
                'PRODUCER_MANIFEST')
        save('producer-scope',dict(manifest=digest,contracts=reviewed,filter=FILTER,
                                   qualification_granted=False,devices_used=False))
    if RELOAD:
        from fault_injection.b3 import service_projection_plan as plan, service_reload_evidence
        from dcatpfi_tools import service_reload_control
        from vllm.config import get_current_vllm_config_or_none, set_current_vllm_config
        from vllm.model_executor.model_loader import get_model_loader_cls
        from vllm.model_executor.model_loader.base_loader import get_bound_model_loader
        from vllm.model_executor.model_loader.reload.direct import reloads_directly
        if 'diagnostic' in PROFILE:
            from dcatpfi_tools import service_reload_probe as probe
            codes,_=probe.reviewed()
            require(probe.MODE==PROFILE['diagnostic'],'RELOAD_DIAGNOSTIC')
            save('rehearsal-trace',dict(mode=probe.MODE,events=sorted(codes),sources=probe.SOURCES,
                                        devices_used=False,qualification_granted=False))
        context=service_reload_evidence.symbol(set_current_vllm_config)
        require(callable(get_current_vllm_config_or_none) and context['name']=='set_current_vllm_config'
                and context['module']=='vllm.config.vllm','RELOAD_CONFIG_API')
        digest,document=plan.installed()
        require(len(dp.scope())==len([c for c in document['contracts'] if c['unit']!='adjacent_scale'])==9 and not document['executable']
                and callable(service_reload_control.command) and callable(service_reload_evidence.observe)
                and callable(DedicatedWorker.dcat_reload_evidence),'RELOAD_INSTALL')
        from vllm_ascend.patch.platform.patch_qwen4_config import Qwen4MoeConfig
        from fault_injection.b3.service_projection_binding import artifacts,verify_geometry
        spec=document['models']['q4']
        artifacts(cfg.model,spec['metadata'])
        metadata=json.loads((Path(cfg.model)/'config.json').read_bytes())
        parsed=Qwen4MoeConfig.from_dict(metadata)
        text=parsed.text_config
        require((parsed.model_type,text.model_type)==('qwen4_exp','qwen4_exp_text') and
                'Qwen4MoeForConditionalGeneration' in parsed.architectures,'RELOAD_MODEL')
        actual=verify_geometry('q4',spec['geometry'],text)
        save('rehearsal',dict(manifest=digest,context=context,rows=sorted({x['row'] for x in document['contracts']}),
                              text_type=text.model_type,geometry=actual,config=spec['metadata']['config.json'],
                              devices_used=False,qualification_granted=False))
    if TP2:
        # Validate both the user CLI and what the one-process serve dispatch
        # passes to the application. The device run still checks the live client.
        from copy import copy
        serving_args=copy(args)
        serving_args.api_server_count=None
        require(dp.validate(serving_args)==sources,'SINGLE_SERVE_DISPATCH')
    cases.verify(ChatCompletionRequest)
    if TP_HEAD:
        require(TP2 and dp.scope()==HEAD_NAMES and len(ORDER)==4,'HEAD_INSTALL')
        for i in range(7):
            req=ChatCompletionRequest.model_validate(head_request(i))
            require(req.return_token_ids and req.ignore_eos and req.temperature==0
                    and req.max_tokens==4 and not req.logprobs,'HEAD_REQUEST')
    if SOAK:
        require(not NUMERIC and (COMBINED or EP_STACK or DP_QUERIES)
                and EXERCISES==['b3.row9.quant_saturation'],'SOAK_SCOPE')
        images=cases.images()
        hashes=[]
        for i in range(17):
            payload=cases.saturation_request(images,i)
            request=ChatCompletionRequest.model_validate(payload)
            require(request.return_token_ids and request.max_tokens==(66 if i>8 else 4)
                    and request.temperature==0 and request.ignore_eos and request.seed==42,'SOAK_REQUEST')
            hashes.append(hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest())
        require(len(set(hashes))==len(hashes),'SOAK_INPUTS')
        save('saturation-waves',dict(protocol=cases.SATURATION_SOAK,hashes=hashes,
             dcat=cases.saturation_waves(False),registry=cases.saturation_waves(True)))
    if BOUND:
        images=cases.images()
        if VISUAL_DELTA:
            for im in images:
                ChatCompletionRequest.model_validate(cases.request(im,4))
            save('bound-visual',cases.visual_plan(images))
        for n in EXERCISES:
            if n in DECLARED_ROUTES or n in DECLARED_VISUAL:
                continue
            if n in DECLARED_TEXT:
                for i in {i for wave in cases.text_waves(n) for i in wave}:
                    ChatCompletionRequest.model_validate(cases.text_request(i,length=TEXT_LENGTH,variant=n))
                continue
            for i in {i for wave in cases.bound_waves(n) for i in wave}:
                request=ChatCompletionRequest.model_validate(cases.bound_request(images,n,i))
                require(request.return_token_ids and request.max_tokens==4 and request.temperature==0
                        and request.ignore_eos and request.seed==42,'BOUND_REQUEST')
        if LOCAL_DELTA:
            save('bound-text',{n:cases.text_hashes(n,length=TEXT_LENGTH) for n in EXERCISES})
        save('bound-waves',{n:dict(indices=cases.bound_waves(n),hashes=cases.bound_hashes(images,n))
                            for n in EXERCISES if n not in DECLARED_TEXT and n not in DECLARED_ROUTES and n not in DECLARED_VISUAL})
    if ROUTE_WAVES:
        images=cases.images()
        for i in range(8):
            request=ChatCompletionRequest.model_validate(cases.route_request(images,i))
            require(request.return_token_ids and request.max_tokens==4 and request.temperature==0
                    and request.ignore_eos and request.seed==42,'ROUTE_REQUEST')
        save('route-waves',dict(protocol=cases.ROUTE_WAVES,indices=cases.route_waves(),
                                hashes=cases.route_hashes(images)))
    if TP_LONG:
        for image in cases.images():
            req=ChatCompletionRequest.model_validate(cases.request(image,cases.TP_DECODE))
            require(req.return_token_ids and req.max_tokens==cases.TP_DECODE
                    and req.ignore_eos and req.temperature==0,'TP_PREFIX_REQUEST')
    if ADDRESS:
        from fault_injection.b3.service_catalogue import describe
        from fault_injection.b3.service_kv_address import adjacent_write
        from fault_injection.b3.service_v41_cache import V41Cache
        from fault_injection.b3.service_qsa_cache import QsaCache
        require(describe(ADDRESS_NAME,'v41' if V41 else 'q4')['mode']=='misdirect_kv'
                and callable(adjacent_write) and dp.scope()==(ADDRESS_NAME,), 'ADDRESS_INSTALL')
        for image in cases.images():
            req=ChatCompletionRequest.model_validate(cases.request(image,8))
            require(req.return_token_ids and req.max_tokens==8 and req.ignore_eos and req.temperature==0,
                    'ADDRESS_REQUEST')
    if DIRECT:
        from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
        for index in range(7):
            req=ChatCompletionRequest.model_validate(cases.direct_request(index))
            require(req.return_token_ids and req.max_tokens==4 and req.temperature==0,'DIRECT_REQUEST')
        tokenizer=DeepseekV41Tokenizer.from_pretrained('/model',local_files_only=True)
        save('direct-inputs',cases.direct_inputs(tokenizer))
    if EP_PREVIOUS or EP_STACK or BOUND:
        from vllm.renderers.base import BaseRenderer
        save('previous-render',cases.previous_render(ChatCompletionRequest,BaseRenderer))
    if BOUNDARY:
        for i,image in enumerate(cases.images()):
            req=ChatCompletionRequest.model_validate(cases.boundary_request(image,i))
            require(req.return_token_ids and req.max_tokens==4 and req.temperature==0,'QSA_WIRE')
    with lease(ROOT,True) as held:
        with lease(ROOT,False) as admitted:
            require(held and not admitted,'LEASE')
    if PREDECESSOR:
        import dcat_qsa_observer
        require(TP2 and not V41 and EXERCISES==[cases.PREDECESSOR_NAME] and not DP_QUERIES,
                'PREDECESSOR_TOPOLOGY')
        ChatCompletionRequest.model_validate(cases.text_request(0,length=8))
        from dcatpfi_tools.b3_display import description
        from fault_injection.b3.service_catalogue import describe
        for n in ORDER:
            require(all(description(describe(n,'q4',site=PROFILE['protocol']))),'DISPLAY_HANDLER')
        dcat_qsa_observer.check()
    require(callable(DedicatedWorker.dcat_visual_step),'WORKER')
    export=OUT/'registry.cfe'
    sp.run(['dcatpfi-registry','export-cfe','--output',str(export)],check=True,timeout=90)
    require(all('mechanism = '+n+'\n' in export.read_text() for n in PUBLIC.values()),'CFE')
    if TRACE:
        from dcatpfi_tools import service_tp_measurement
        import inspect
        from torch_npu import profiler
        require(callable(service_tp_measurement.create),'PROFILE_INSTALL')
        inspect.signature(profiler.tensorboard_trace_handler).bind(
            '/evidence/tp-check',worker_name='tp-check',analyse_flag=False)
        inspect.signature(profiler._ExperimentalConfig).bind(profiler_level=profiler.ProfilerLevel.Level1)
        inspect.signature(profiler.profile).bind(
            activities=[profiler.ProfilerActivity.CPU,profiler.ProfilerActivity.NPU],
            record_shapes=False,profile_memory=False,with_stack=False,
            on_trace_ready=None,experimental_config=None)
    save('precheck',dict(argv=COMMAND,**EXIT_PROOF,tp_profile=TRACE,numeric_sample=NUMERIC,paired_control=paired_control(),software=software(),sources=sources,variants=PUBLIC,trial=False,
                          preprocessing=image_span() if V41 else None,
                          devices_used=False,control=False,plugin=False,qualification_granted=False))


def check_window():
    # The host guard latches this marker. Keep cleanup and evidence collection reachable.
    require(not (OUT/'window-hold').exists(),'WINDOW_HOLD')


def command(label,argv):
    result=sp.run(argv,capture_output=True,text=True,timeout=235)
    save(label+'-command',dict(argv=argv,exit=result.returncode))
    (OUT/(label+'.log')).write_text(result.stdout+result.stderr)
    files=[s[10:] for s in result.stdout.splitlines() if s.startswith('JSON_FILE=')]
    require(len(files)==1,label+' NO_RESULT '+result.stderr[-180:])
    record=json.loads(Path(files[0]).read_bytes())
    save(label,record)
    if RELEASE:
        require(record.get('model_release')==RELEASE.receipt,'MODEL_RELEASE_RECEIPT '+label)
    require(result.returncode==record['exit_code']==0,label+' '+str(record.get('code','EXIT')))
    return record


def idle(label):
    r=call('status',{})
    save(label,r)
    require(r['exit_code']==0 and r['active_key'] is None and r['service']==RUN and
            [v['rank'] for v in r['ranks']]==[0,1] and all(
            v['ok'] and v['value']['owner'] is None and v['value']['report']==dict(idle=True,pins=0)
            for v in r['ranks']), 'AUDIT')


def head_request(index):
    # Keep non-finite test values out of the JSON logprob payload.
    payload=cases.text_request(index)
    del payload['logprobs'],payload['top_logprobs']
    return payload


def infer(label,indices,*,previous=False,variant=None):
    check_window()
    images=cases.images()
    # The first image compiles the QSA kernels before any binding is armed.
    # Reuse the cold image protocol only here. Never retry a timed out call.
    timeout=640 if PREDECESSOR and label.startswith('scale-') else 300 if TP2 and not V41 and label=='warmup' else 140
    # Two distinct decode predecessors, a redirected store and a later reader.
    length=8 if ADDRESS or PREDECESSOR else TEXT_LENGTH
    if TP_LONG and label!='warmup':
        length=cases.TP_DECODE
    def one(index):
        payload=(head_request(index) if TP_HEAD else cases.text_request(index,length=length) if PREDECESSOR else cases.bound_request(images,variant,index) if BOUND and variant not in DECLARED_VISUAL and variant not in DECLARED_TEXT and variant not in DECLARED_ROUTES
                 and label not in ('warmup','cache-decode')
                 else cases.saturation_request(images,index) if SOAK and label!='warmup'
                 else cases.text_request(index,length=length,variant=variant) if DP_TEXT or CACHE_DELTA or variant in DECLARED_TEXT else cases.route_request(images,index) if ROUTE_WAVES and label!='warmup'
                 else cases.direct_request(index) if DIRECT and label!='warmup'
                 else cases.boundary_request(images[index],index) if BOUNDARY and label!='warmup'
                 else cases.previous_request(images[index],index) if previous and label!='warmup'
                 else cases.request(images[index],length))
        raw=json.dumps(payload,sort_keys=True).encode()
        req=urllib.request.Request(BASE+cases.ENDPOINT,data=raw,
                headers={'Content-Type':'application/json','X-Dcat-Test':os.environ['DCAT_TESTER_KEY']})
        try:
            check_window()
            with urllib.request.urlopen(req,timeout=timeout) as res:
                data=json.load(res)
        except urllib.error.HTTPError as exc:
            # Keep only bounded diagnostic categories, never headers or input data.
            with exc:
                detail=exc.read(16384)
            try:
                info=json.loads(detail)
            except (ValueError,UnicodeError):
                info=None
            error=info.get('error',info) if isinstance(info,dict) else {}
            key=error.get('param') if isinstance(error,dict) else None
            save(label+'-error-'+str(index),dict(status=exc.code,index=index,
                 param=key if type(key) is str and key in payload else None,
                 input_sha256=hashlib.sha256(raw).hexdigest(),
                 response_prefix_sha256=hashlib.sha256(detail).hexdigest()))
            raise
        ids,text,reason=cases.choice(data,payload['max_tokens'] if SOAK else length)
        return dict(input_sha256=hashlib.sha256(raw).hexdigest(),index=index,tokens=ids,text=text,
                    reasoning=reason,response=data)
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        results=list(pool.map(one,indices))
    save(label,results)
    return results


def startup_views():
    first=json.loads((ROOT/'start-0').read_bytes())
    count=first['frontend']['api_count']
    require(type(count) is int and count in (1,2) and
            (API_COUNT is None or count==API_COUNT),'RUNTIME_API_COUNT')
    require({f.name for f in ROOT.glob('start-*')}=={f'start-{i}' for i in range(count)},
            'REGISTRATION_SET')
    views=[json.loads((ROOT/f'start-{i}').read_bytes()) for i in range(count)]
    require(all(x['frontend']['api_index']==i and x['frontend']['api_count']==count
                for i,x in enumerate(views)),'API_IDENTITY')
    return views


def authorize():
    from dcatpfi_tools.service_replicas import merge_views
    snapshots=startup_views()
    save('startup',snapshots)
    if RELEASE:
        check_members(snapshots[0]['identity'])
    if V41 or TP_HEAD or TP_SUM or ADDRESS or (PRODUCERS and not (DP_EXPERT or DP_QUERIES)):
        require(len(snapshots)==1,'API_COUNT')
        x=snapshots[0]
        require(x['frontend']['run']==RUN and x['members']==[0,1] and x['tp_groups']=={'0':[0,1]}
                and [v['rank'] for v in x['identity']]==[0,1]
                and all(v['tp']==[0,1] and v['ep']==([0,1] if V41 else None) and v['runtime']['dp']==1
                        and v['profile']==('v41-tp2-ep2' if V41 else 'q4-tp2') for v in x['identity']),'TP_TOPOLOGY')
        census=dict(boots={v['rank']:v['boot'] for v in x['identity']})
    else:
        census=merge_views(snapshots)
        require(census['run']==RUN and census['tp']=={0:[0],1:[1]} and census['ep']==[0,1],'TOPOLOGY')
    if READ_EDGES:
        # Observe the same short input before a grant even exists. No cache
        # intervention here: no-fault repeats do not model a clean transition.
        infer('warmup',[6])
        idle('control-initial')
        for i in range(0 if PREDECESSOR else 8):
            require(not (ROOT/'permit.json').exists() and not (ROOT/'isolated').exists(),
                    'EXPECTED_UNAUTHORIZED_CONTROL')
            infer('control-'+str(i),[0])
            idle('control-'+str(i)+'-idle')
    selected=EXERCISES
    if DP_CACHE or CACHE_DELTA:
        require(len(snapshots)==1 and not (ROOT/'permit.json').exists(),'CACHE_STARTUP_SCOPE')
        # Compile on the ordinary single prompt before the first wide batch.
        # Do not change the request set, per-call deadline or retry on timeout.
        infer('warmup',[6])
        idle('cache-warmup-idle')
        # No permission exists yet. Let the actual decode select its backend.
        infer('cache-decode',list(range(7)))
        idle('cache-decode-idle')
        require(not any((ROOT/m).exists() for m in ('permit.json','hold','isolated')),'CACHE_STARTUP_CONTROL')
        if CACHE_DELTA:
            report=command('cache-discovery',['dcat','list'])
            adapter,names=local_cache,LOCAL_DELTA
        else:
            report=call('list',{})
            save('cache-discovery',report)
            adapter,names=local_text,local_text.NAMES
        snapshots=[adapter.after_decode(snapshots[0],report,names=names)]
        blocked=adapter.unavailable(snapshots[0],names=names)
        require(not CACHE_DELTA or not blocked,'CACHE_MISSING_DECLARED '+str(blocked)[:220])
        selected=[n for n in EXERCISES if n not in blocked]
        save('cache-scope',dict(available=selected,blocked=blocked))
        require(selected,'CACHE_NO_BOUND_TARGETS')
    targets={}
    scopes={}
    for n in selected:
        records={str(x['rank']):x['sites'][n] for x in snapshots[0]['sites']}
        require(set(records)=={'0','1'},'TARGET_MEMBERS')
        if DP_TEXT or n in DECLARED_TEXT:
            verify_sites=(local_attention if ATTENTION_DELTA else local_roles if ROLES_DELTA else
                          local_cache if CACHE_DELTA or TAIL_DELTA else local_text).verify_sites
            from fault_injection.b3.service_snapshot_ownership import Owners
            require(all(x.get('candidate_only') is True and x.get('reason')=='DP2_READ_ONLY'
                        and 'permit' not in x for x in records.values()),
                    'TEXT_UNBOUND '+str([v.get('reason') for v in records.values()]))
            ids=snapshots[0]['identity']
            roster=Owners.bind(census,ids)
            verify_sites([records[str(r)] for r in roster.members],roster,ids,n)
        elif n in DECLARED_VISUAL:
            from dcatpfi_tools.service_replica_target import visual_target
            ids={x['rank']:x for x in snapshots[0]['identity']}
            require(VISUAL_DELTA and all(x.get('candidate_only') is True and x.get('reason')=='DP2_READ_ONLY'
                    and 'permit' not in x for x in records.values()),'NO_VISUAL_TARGET')
            target=visual_target(census,ids,{int(k):v for k,v in records.items()},n,
                                 software=snapshots[0]['identity'][0]['software']['sha256'])
            target.validate(census)
        elif COMBINED and n not in DECLARED_ROUTES:
            from fault_injection.b3.service_snapshot_ownership import Owners
            ids=snapshots[0]['identity']
            roster=Owners.bind(census,ids)
            proof=combined_trial.selection([records[str(r)] for r in roster.members],roster,ids,n)
            scopes[n]=proof
        elif PRODUCERS:
            require(all(item.get('reason')=='ValueError SERVICE_READ_ONLY' and 'permit' not in item
                        for item in records.values()),'NO_PROJECTION_TARGET '+str([x.get('reason') for x in records.values()]))
            if DP_QUERIES:
                from fault_injection.b3.service_qsa_replicas import verify_sites
                from fault_injection.b3.service_snapshot_ownership import Owners
                roster=Owners.bind(census,snapshots[0]['identity'])
                verify_sites([records[str(r)] for r in roster.members],roster,snapshots[0]['identity'],n,
                             weight_layers=WEIGHT_LAYERS if DP_PERSISTENT and n in WEIGHTS else None)
            elif DP_EXPERT:
                from fault_injection.b3.service_expert_replica import verify,verify_inputs
                from fault_injection.b3.service_snapshot_ownership import Owners
                roster=Owners.bind(census,snapshots[0]['identity'])
                sites=[records[str(r)] for r in roster.members]
                if EP_PACKETS:
                    verify_inputs(sites,roster,n,layered=EP_STACK or EP_ROUTES)
                else:
                    verify(sites,roster)
            else:
                verify_group([records['0'],records['1']],[0,1])
                if SHARED_INPUTS or EP_INPUTS:
                    require(all(r['dispatch']['temporary']==n for r in records.values()),'SHARED_NAME')
        elif TP_HEAD:
            from fault_injection.b3.service_catalogue import CONTRACTS, VOCAB_NAME
            from fault_injection.b3.service_vocabulary_group import validate_group as block
            from fault_injection.b3.service_reduction_site import validate_group as projection
            require(all(r.get('reason')=='ValueError SERVICE_READ_ONLY' and 'permit' not in r
                        and r.get('witness') and r['rank']==i and r['boot']==census['boots'][i]
                        and r['semantic']['name']==n for i,r in enumerate(records.values())),
                    'HEAD_NO_TARGET '+str([r.get('reason') for r in records.values()]))
            (block if n==VOCAB_NAME else projection)([records[str(i)] for i in (0,1)],[0,1],CONTRACTS[n])
        elif ADDRESS:
            require(n==ADDRESS_NAME and all(item.get('reason')=='ValueError SERVICE_READ_ONLY'
                    and 'permit' not in item and item.get('witness')
                    and item['method']==('V41Cache' if V41 else 'QsaCache')
                    and item['role']=='main_cache' for item in records.values()),
                    'ADDRESS_NO_TARGET '+str([r.get('reason') for r in records.values()]))
        elif TP_SUM:
            from fault_injection.b3.service_tp_site import validate_group
            from fault_injection.b3.service_catalogue import CONTRACTS
            require(all(x.get('reason')=='ValueError SERVICE_READ_ONLY' and x.get('witness')
                        and x['method']==('V41Sum' if V41 else 'Q4Sum') for x in records.values()),
                    'TP_NO_TARGET '+repr([x.get('reason') for x in records.values()]))
            validate_group([records['0'],records['1']],[0,1],CONTRACTS[n])
        elif V41:
            require(all(x['reason']=='ValueError SERVICE_READ_ONLY' and x['method']=='V41Visual'
                        and x['dispatch']['operation']=='linear' for x in records.values()),'NO_LINEAR_TARGET')
        else:
            require(all(x.get('candidate_only') and x['reason']=='DP2_READ_ONLY' for x in records.values()),
                    'NO_VISUAL_TARGET')
        targets[n]={r:x['witness'] for r,x in records.items()}
    if COMBINED:
        save('combined-scope',scopes if BOUND else scopes[saturation()])
    grant=dict(scope='isolated-development',expires=int(time.time())+2950,
               boots={str(k):v for k,v in census['boots'].items()},targets=targets)
    raw=json.dumps(grant,sort_keys=True).encode()
    file=ROOT/'permit.json'
    check_window()
    with file.open('xb') as f:
        f.write(raw)
    file.chmod(0o400)
    save('permit-scope',dict(sha256=hashlib.sha256(raw).hexdigest(),**grant))
    return selected


def exercise(n,registry):
    check_window()
    from functools import partial
    request=partial(infer,variant=n)
    text_case=DP_TEXT or n in DECLARED_TEXT
    visual_case=n in DECLARED_VISUAL
    projection=COMBINED and not text_case and not visual_case and n not in DECLARED_ROUTES
    name=DECLARED_TEXT[n] if n in DECLARED_TEXT else DECLARED_ROUTES[n] if n in DECLARED_ROUTES else PATCH_PUBLIC[n] if visual_case else PUBLIC[n]
    label=('cfe-' if registry else 'dcat-')+name.split('.')[-1]
    prog='dcatpfi-registry' if registry else 'dcat'
    selector=section(name) if registry else name
    switch,query,off=('enable','status','disable') if registry else ('inject','query','clean')
    command(label+'-show',[prog,'show',selector])
    samples=cases.cases(V41) if TP_HEAD or TP_SUM or V41 or ADDRESS or PRODUCERS else [[0,1],[2,3],[4,5,6]]
    if ROUTED_BATCH:
        samples=cases.routed_samples()
    elif DP_QUERIES or V41_BATCH or (EP_PACKETS and not EP_ROUTES and n in SHARED_NAMES):
        samples=cases.ep_shared_samples()
    if BOUNDARY:
        samples=cases.boundary_samples()
    paired=EP_PREVIOUS
    if EP_STACK:
        from fault_injection.b3.service_catalogue import CONTRACTS
        paired=CONTRACTS[n].mode=='previous'
    if paired:
        samples=cases.previous_samples()
    if ROUTE_WAVES:
        samples=cases.route_waves()
    if SOAK:
        samples=cases.saturation_waves(registry)
    if BOUND and projection:
        samples=cases.bound_waves(n)
        expected_hashes=cases.bound_hashes(cases.images(),n)
    if visual_case:
        samples=cases.visual_batches()
    if text_case:
        samples=cases.text_waves(n)
    base=request(label+'-base',samples[0],previous=paired)
    if BOUND and projection:
        require([x['input_sha256'] for x in base]==expected_hashes[0],'BOUND_BASE_DRIFT')
    def compare(phase,first):
        controls=[first]+[request(f'{label}-paired-{phase}-{i}',items)
                          for i,items in enumerate(samples) if i]
        if TP_HEAD:
            require([[x['input_sha256'] for x in wave] for wave in controls]==
                    [[hashlib.sha256(json.dumps(head_request(i),sort_keys=True).encode()).hexdigest()
                      for i in items] for items in samples],'HEAD_PAIRED_INPUT')
            return
        require([[x['input_sha256'] for x in wave] for wave in controls]==
                (cases.text_hashes(n,length=TEXT_LENGTH) if text_case else cases.route_hashes(cases.images())),'PAIRED_INPUT_DRIFT')
    if ROUTE_WAVES or text_case or TP_HEAD:
        compare('base',base)
        idle(label+'-paired-base-idle')
    references=[]
    if PRODUCERS and not V41 and not NUMERIC:
        from fault_injection.b3.service_catalogue import CONTRACTS
        if CONTRACTS[n].mode=='shared_int8':
            references=cases.shared_references(request,label,samples,'base')
    criteria=FILTER if PRODUCERS else {}
    options=['--module-glob',criteria['module_glob']] if PRODUCERS and not COMBINED else []
    if DP_PERSISTENT and n in WEIGHTS:
        criteria=weight_filter(WEIGHT_LAYERS)
        options.extend(['--layers',criteria['layers']])
    check_window()
    opened=command(label+'-open',[prog,switch,selector,*options])
    try:
        waves=[]
        prior_tp=None
        for i,inputs in enumerate(samples):
            check_window()
            responses=request(label+'-wave-'+str(i),inputs,previous=paired)
            if BOUND and projection:
                require([x['input_sha256'] for x in responses]==expected_hashes[i],'BOUND_INPUT_DRIFT')
            if SOAK:
                images=cases.images()
                hashes=[hashlib.sha256(json.dumps(cases.saturation_request(images,k),sort_keys=True).encode()).hexdigest()
                        for k in inputs]
                require([x['input_sha256'] for x in responses]==hashes,
                        'SOAK_INPUT_DRIFT')
            if ROUTE_WAVES:
                require([x['input_sha256'] for x in responses]==cases.route_hashes(cases.images())[i],
                        'ROUTE_INPUT_DRIFT')
            q=command(label+'-query-'+str(i),[prog,query,selector])
            require(q['active_key']==opened['active_key'] and len(q['ranks'])==2,'ACTIVE')
            if PRODUCERS and not text_case:
                require([r['rank'] for r in q['ranks']]==[0,1] and all(r['ok'] for r in q['ranks']),
                        'QSA_MEMBERS')
            reports=[r['value']['report'] for r in q['ranks']]
            if TP_HEAD:
                require([r['rank'] for r in q['ranks']]==[0,1] and all(r['ok'] for r in q['ranks'])
                        and all(r['replica_axis']['delivery_requested'] for r in reports),'HEAD_MEMBERS')
            if TP_LONG:
                save(label+'-coverage-'+str(i),cases.tp_continuity(reports,prior_tp,len(inputs)))
                prior_tp=reports
            if projection:
                waves.append(combined_trial.wave(q,opened))
                continue
            if EP_PACKETS:
                require(all(r['first_failure'] is None and not r['rejected'] and not r['pending_join']
                            and not r['attempts']['failed'] and not r['recovery_required']
                            for r in reports), 'EP_QUERY_JOIN')
            waves.append(dict(hits=[r['attempts'].get('hits',0) for r in reports],
                              readers=[r['readers'] for r in reports],
                              failures=[r['first_failure'] for r in reports],
                              tokens=[x['tokens'] for x in responses]))
            if SOAK:
                waves[-1]['progress']=cases.saturation_progress(reports,expert=EP_STACK)
    finally:
        # Never reissue an uncertain command. The CLI independently verifies
        # the current binding before clean. A lost response isolates this run.
        if not (ROOT/'isolated').exists():
            after=command(label+'-clean',[prog,off,selector])
    idle(label+'-idle')
    restored=request(label+'-restored',samples[0],previous=paired)
    if ROUTE_WAVES or text_case or TP_HEAD:
        compare('restored',restored)
    if references:
        require(cases.shared_references(request,label,samples,'restored')==references,'SHARED_INPUTS')
    idle(label+'-final')
    require(after['recovery_proven'] and all(r['idle_audit'] and r['bytes_verified']
            for r in after['ranks']) and len(after['ranks'])==2,'RECOVERY')
    require([x['input_sha256'] for x in restored]==[x['input_sha256'] for x in base],'PAIR')
    if projection:
        result,proof=combined_trial.finish(opened,after,q,waves,registry=registry,bound=BOUND)
        result.update(name=n,public=name,entry=prog,baseline=[x['tokens'] for x in base],
                      restored=[x['tokens'] for x in restored])
        save(label+'-continuity',proof)
        save(label+'-result',result)
        return result
    multiple=all(sum(b['hits'])>sum(a['hits']) and sum(b['readers'])>sum(a['readers'])
                 for a,b in zip(waves,waves[1:]))
    if PRODUCERS and not (text_case or visual_case):
        # One response per real Worker. A B1 skip does not interrupt an armed
        # shared-scale session, and an unchanged peer cannot mask a missing rank.
        previous=[0,0]
        triggers=[]
        for w in waves:
            now=w['hits']
            require(len(now)==2 and all(b>=a for a,b in zip(previous,now)), 'PRODUCER_COUNTS')
            triggers.append([b-a for a,b in zip(previous,now)])
            previous=now
        # One actual owner can drop the excess while other ranks read the
        # unchanged merge operands. Compare per-wave increments, not totals.
        multiple=sum((any if EP_ROUTES else all)(c>0 for c in delta) for delta in triggers)>=2
    result=dict(name=n,public=name,entry=prog,waves=waves,owner=opened['active_key'],
                both=all(x>0 for x in waves[-1]['hits']+waves[-1]['readers']),
                continued=multiple,baseline=[x['tokens'] for x in base],
                restored=[x['tokens'] for x in restored],audit=True,qualification_granted=False)
    if PRODUCERS and not (text_case or visual_case):
        result.update(changed_read_deltas=triggers,selection=criteria,partial_scope=True)
        if references:
            result['shared_reference_waves']=references
    save(label+'-result',result)
    if TP_HEAD:
        require(result['continued'] and all(r['replica_axis']['delivery_sample']
                    and r['replica_axis']['sampled']==r['steps'] and r['replica_axis']['outside']==0
                    and not r['attempts']['failed'] and not r['rejected'] and not r['missing']
                    for r in reports),'HEAD_READER')
    if text_case:
        keys=('first_failure','missing','rejected') if DP_CACHE or CACHE_DELTA or TAIL_DELTA or ROLES_DELTA or ATTENTION_DELTA or DP_ROLES or DP_ATTENTION else ('first_failure','missing','rejected','fused_steps')
        require(all(not any(r[k] for k in keys)
                    and not r['attempts']['failed'] and not r['replica_axis']['omitted']
                    for r in reports),'TEXT_READER')
        require(multiple,'TEXT_PERSISTENCE_MISSING')
    if SOAK:
        require(result['both'] and result['continued'] and all(not r['first_failure']
                    and not r['attempts']['failed'] and not r['rejected'] and not r['open_step']
                    and not r['recovery_required'] for r in reports),'SOAK_STATE')
        save(label+'-continuity',cases.saturation_proof(reports,waves,expert=EP_STACK,registry=registry))
    if EP_ROUTES:
        cases.route_detail(reports)
        first=reports[0]['domain_changes']
        require(all(r['attempts']['failed']==0 and not r['pending_join']
                    and not r['open_step'] and not r['recovery_required']
                    and len(first)==r['completed_steps']==r['steps']==len(r['records'])>0
                    and r['domain_changes']==first and r['domain_sha256']==reports[0]['domain_sha256']
                    and r['active_pairs']>0 and r['readers']>0 for r in reports),'EP_ROUTE_READS')
        require(sum(x>0 for x in first)>1 and result['continued'],
                'EP_ROUTE_UNTRIGGERED')
    elif EP_PACKETS:
        require(all(r['attempts']['failed']==0 and not r['pending_join']
                    and not r['open_step'] and not r['recovery_required']
                    and r['completed_steps']==r['steps']>0 and (SOAK or r['steps']==len(r['records']))
                    and r['dispatch_steps']*2==r['readers'] and r['active_pairs']>0
                    and r['experts_seen'] for r in reports),'EP_PACKET_READS')
    elif EP_W13:
        require(result['both'] and result['continued'] and all(
                r['attempts']['failed']==0 and not r['pending_join'] and
                not r['open_step'] and not r['recovery_required']
                and r['completed_steps']==r['steps']==len(r['records'])>0
                and r['attempts']['hits']*2==r['readers'] and r['active_pairs']>0
                and r['experts_seen'] for r in reports),'EP_GROUPED_READS')
    elif GROUPED:
        require(all(r['attempts']['failed']==0 and not r['open_step'] and not r['unobserved']
                    and r['completed_steps']==r['steps']>0 and not r['recovery_required']
                    and r['events']['combined']*2==r['events']['intact_pairs']==r['readers']>0
                    for r in reports),'EXPERT_READS')
    elif SHARED_SNAPSHOTS or SHARED_INPUTS or EP_INPUTS:
        require(all(r['attempts']['failed']==0 and not r['open_step']
                    and r['events']['joins']==r['events']['gate_activations']>0
                    and 2*r['events']['joins']==r['readers']==sum(r['physical_reads'].values())
                    for r in reports),'SHARED_READS')
        # A written but unvisited physical layer remains explicitly uncovered.
        # The independent reviewer requires full coverage to grant dual_pass.
    elif visual_case:
        require(result['both'] and multiple and all(sum(w['readers'])==sum(map(len,samples[:i+1]))
                for i,w in enumerate(waves)),'PATCH_CONSUMPTION')
    elif PRODUCERS and not text_case:
        # Actual co-scheduling, numerical changes and recovered bytes are
        # reviewed separately. A single-request wave can legitimately skip.
        require(all(r['attempts']['failed']==0 and not r['open_step'] and not r['unobserved'] and
                    r['events']['closed_producers']==r['events']['producers'] and
                    r['events']['declared_reads']==r['readers']>0 for r in reports),
                'PRODUCER_READS')
    if DP_EXPERT and not (text_case or visual_case):
        require(sum(r['from_peer'] for r in reports)>0,'EP_NO_PEER')
        if EP_STACK:
            require(all(r['paths'] and set(r['by_path'])==set(r['paths'])
                        and len(r['paths'])==len(r['frames'])
                        and r['attempts']['attempts']==len(r['paths'])*r['steps']
                        for r in reports),'EP_LAYER_RESULTS')
    elif W13:
        require(result['both'] and result['continued'] and all(
            r['events']['combined']==r['attempts']['hits']>0
            and 2*r['events']['changed']==r['events']['valid']>0
            and len(r['changed_rows'])==2 and all((k.endswith('.w13') and v>0)
                or (k.endswith('.w2') and not v) for k,v in r['changed_rows'].items())
            for r in reports),'W13_CONSUMPTION')
    elif SNAPSHOTS:
        require(all(r['events']['persistent_reads']==r['readers']==r['attempts']['hits']>0
                    and r['snapshot']['active'] and r['snapshot']['writes']>=len(r['physical_reads'])
                    and r['events']['persistent_rows']==r['events']['valid_rows_read']>0
                    and not any(r['changed_rows'].values()) for r in reports),'PERSISTENT_READS')
    if ADDRESS:
        require(result['both'] and multiple and all(
                r['mode']=='misdirect_kv' and r['role']=='main_cache' and not r['missing']
                and not r['attempts']['failed'] and not r['rejected']
                and r['reader']==('npu_sparse_flash_mla' if V41 else 'generic_block_sparse_attention')
                and t['address_pairs']==t['changed']>=t['read_address_pairs']==t['read_misdirected']>0
                for r in reports for t in [r['joint_cache' if V41 else 'cache']]),'ADDRESS_READERS')
    if TP_SUM:
        if TP_LONG:
            require(all(r['steps']>32 for r in reports) and
                    [r['final'] for r in after['evidence']['applied']]==reports,'TP_LONG_RESTORE')
        require(result['both'] and result['continued'] and all(
                r['steps']==r['sums']==r['unchanged_sources']==r['readers']
                and len(r['receipts'])==(min(32,r['steps']) if TP_LONG else r['steps'])
                and r['missing']==r['refusals']==r['attempts']['failed']==0 and r['monitor_active']
                and r['native_proven'] is False for r in reports) and
                all(reports[0][k]==reports[1][k] for k in ('digest','membership_sha256','steps')),
                'TP_SUM_EVIDENCE')
    require(not any(x for w in waves for x in w['failures']),'BUSINESS_CALL')
    return result


def text_control(proc,start):
    """Reproduce the sealed request sequence only. No permission, switch or reset."""
    from dcatpfi_tools.service_replicas import merge_views
    views=startup_views()
    save('startup',views)
    census=merge_views(views)
    require(len(views)==1 and census['run']==RUN and census['tp']=={0:[0],1:[1]}
            and census['ep']==[0,1] and len(views[0]['sites'])==2 and
            all(set(row['sites'])==set(EXERCISES) and all(
                item.get('candidate_only') is True and item['reason']=='DP2_READ_ONLY' and 'permit' not in item
                for item in row['sites'].values()) for row in views[0]['sites']),'TEXT_CONTROL_SITES')
    def check():
        require(proc.poll() is None and time.monotonic()-start<2670,'WINDOW')
        require(not any((ROOT/x).exists() for x in ('permit.json','isolated','hold')),'CONTROL_NOT_IDLE')
    check()
    infer('warmup',[6])
    idle('pre-traffic')
    for index,n in enumerate(EXERCISES):
        for side in range(2):
            group=2*index+side
            expected=cases.text_hashes(n)
            for phase in range(3):
                for i,items in enumerate(cases.text_waves(n)):
                    check()
                    wave=f'plain-{group}-{phase}-{i}'
                    rows=infer(wave,items)
                    require([x['input_sha256'] for x in rows]==expected[i],'TEXT_CONTROL_INPUT')
                    idle(wave+'-idle')
                    check()
            yield dict(cycle=group,run=RUN,name=n,authorized=False,injections=0,passes=3)


def route_control(proc,start):
    """No grant, no switch. Three passes mirror the submitted B/C/D order only."""
    from dcatpfi_tools.service_replicas import merge_views
    views=startup_views()
    save('startup',views)
    census=merge_views(views)
    require(len(views)==1 and census['run']==RUN and census['tp']=={0:[0],1:[1]}
            and census['ep']==[0,1] and len(views[0]['sites'])==2 and
            all(set(row['sites'])==set(EXERCISES) and all(
                item.get('reason')=='ValueError SERVICE_READ_ONLY' and 'permit' not in item
                for item in row['sites'].values()) for row in views[0]['sites']),'CONTROL_SITES')
    def clear():
        require(proc.poll() is None and time.monotonic()-start<2670,'WINDOW')
        require(not any((ROOT/x).exists() for x in ('permit.json','isolated','hold')),'CONTROL_NOT_IDLE')
    clear()
    infer('warmup',[6])
    idle('pre-traffic')
    expected=cases.route_hashes(cases.images())
    for group in range(4):
        for stage in range(3):
            label=f'plain-{group}-{stage}'
            for index,items in enumerate(cases.route_waves()):
                clear()
                wave=f'{label}-{index}'
                rows=infer(wave,items)
                require([x['input_sha256'] for x in rows]==expected[index],'ROUTE_INPUT_DRIFT')
                idle(wave+'-idle')
                clear()
        yield dict(cycle=group,run=RUN,authorized=False,injections=0,passes=3)


def control_wave(index):
    """Same warmup, images, request order and client concurrency. No permit or switching."""
    label='control-'+str(index)
    empty=lambda: not (ROOT/'permit.json').exists() and not (ROOT/'isolated').exists()
    require(empty(),'CONTROL_NOT_IDLE')
    times=[]
    for name,items in [('base',[0,1]),('wave-0',[0,1]),('wave-1',[2,3]),
                       ('wave-2',[4,5,6]),('restored',[0,1])]:
        start=time.monotonic()
        infer(label+'-'+name,items)
        times.append([start,time.monotonic()])
        idle(label+'-'+name+'-idle')
        require(empty(),'CONTROL_STATE')
    return dict(cycle=index,intervals=times,authorized=False)


def run():
    start=time.monotonic()
    check_window()
    save('starting',dict(argv=COMMAND,**EXIT_PROOF,tp_profile=TRACE,numeric_sample=NUMERIC,run=RUN,plugin=False,qualification_granted=False))
    check_window()
    proc=sp.Popen(COMMAND)
    done=[]
    try:
        while time.monotonic()-start<1560:
            check_window()
            require(proc.poll() is None,'SERVICE_EXIT')
            if SOCKET.exists() and (ROOT/'open').exists():
                try:
                    with urllib.request.urlopen(BASE+'/health',timeout=4) as res:
                        if res.status==200:
                            break
                except OSError:
                    pass
            time.sleep(1)
        else:
            raise TimeoutError('STARTUP')
        check_window()
        idle('initial')
        if GROUP_REFERENCE or SHARED_REFERENCE:
            snapshots=startup_views()
            save('startup',snapshots)
            require(len(snapshots)==1 and snapshots[0]['members']==[0,1]
                    and not (ROOT/'permit.json').exists(),'REFERENCE_LAYOUT')
            sites=[row['sites'][ORDER[0]] for row in snapshots[0]['sites']]
            verify_group(sites,[0,1])
            require(all(row['reason']=='ValueError SERVICE_READ_ONLY' for row in sites),'REFERENCE_GRANT')
            infer('warmup',[6])
            idle('pre-observation')
            (ROOT/'observe-next').touch(exist_ok=False)
            first,=infer('observe',[0])
            for rank in (0,1):
                proof=json.loads((ROOT/(('shared-read-' if SHARED_REFERENCE else 'gmm-read-')+str(rank))).read_bytes())
                save('readback-'+str(rank),proof)
                if SHARED_REFERENCE:
                    require(proof['complete'] and not proof['failure'],'SHARED_READ_INCOMPLETE')
                require(proof['rank']==rank and proof['boot']==snapshots[0]['identity'][rank]['boot']
                        and proof['pins']==proof['injections']==0 and proof['reads']
                        and not (ROOT/'permit.json').exists(),'REFERENCE_PROOF')
            idle('post-observation')
            repeat,=infer('repeat',[0])
            require(first['input_sha256']==repeat['input_sha256'],'REFERENCE_INPUT')
            done.append(dict(run=RUN,injections=0,same_tokens=first['tokens']==repeat['tokens'],
                             qualification_granted=False))
        elif RELOAD:
            snapshots=startup_views()
            save('startup',snapshots)
            require(len(snapshots)==1 and [r['rank'] for r in snapshots[0]['sites']]==[0,1]
                    and all(r.get('projection_inventory',{}).get('referenced',0)==
                            r.get('projection_inventory',{}).get('declared',-1)>0
                            for r in snapshots[0]['sites']),'RELOAD_INCOMPLETE_BINDING')
            infer('warmup',[6])
            first=infer('before-reference',[0])
            idle('pre-reference')
            require(time.monotonic()-start<2250,'RELOAD_TIME')
            proof=call('reference-reload',dict(run=RUN))
            save('reload',proof)
            require(proof['exit_code']==0 and proof['rehearsal'] and not proof['qualification_granted'],
                    'RELOAD_REFUSED '+str(proof.get('code'))[:175])
            idle('post-reference')
            second=infer('after-reference',[0])
            require(first[0]['input_sha256']==second[0]['input_sha256'],'REFERENCE_INPUT')
            done.append(dict(run=RUN,same_tokens=first[0]['tokens']==second[0]['tokens'],
                             same_text=first[0]['text']==second[0]['text'],injections=0,
                             qualification_granted=False))
        elif TEXT_CONTROL:
            done.extend(text_control(proc,start))
        elif ROUTE_CONTROL:
            done.extend(route_control(proc,start))
        elif paired_control():
            from dcatpfi_tools.service_replicas import merge_views
            views=startup_views()
            save('startup',views)
            census=merge_views(views)
            require(census['run']==RUN and census['tp']=={0:[0],1:[1]}
                    and census['ep']==[0,1],'CONTROL_GROUP')
            infer('warmup',[6])
            for i in range(8):
                require(proc.poll() is None and time.monotonic()-start<2670,'WINDOW')
                done.append(control_wave(i))
        else:
            check_window()
            selected=authorize()
            command('catalogue',['dcat','list'])
            if not (READ_EDGES or DP_CACHE or CACHE_DELTA):
                infer('warmup',[6])
            for name in selected:
                if PREDECESSOR:
                    import qsa_scale_trial
                    require(proc.poll() is None and time.monotonic()-start<2670,'WINDOW')
                    done.append(qsa_scale_trial.run(sys.modules[__name__],name))
                    continue
                for registry in ((False,) if NUMERIC else (False,True)):
                    require(proc.poll() is None and time.monotonic()-start<2670,'WINDOW')
                    done.append(exercise(name,registry))
                    if BOUND:
                        combined_trial.check_order(done, text=cases.VISUAL_DELTA_NAMES if VISUAL_DELTA else cases.ROUTE_DELTA_NAMES if ROUTE_DELTA else LOCAL_DELTA if LOCAL_DELTA else
                                                   NORM if not DELTA and not EDGE_DELTA else None, delta=DELTA, edge=EDGE_DELTA)
            if BOUND:
                require(len(done)==2*len(EXERCISES),'BOUND_COUNT')
        idle('ending')
        save('completed',dict(run=RUN,results=done,plugin=False,qualification_granted=False))
    finally:
        for marker in ('hold','isolated','open',*sorted(p.name for p in ROOT.glob('ack-*'))):
            if (ROOT/marker).exists():
                save('exit-'+marker,json.loads((ROOT/marker).read_bytes()))
        if proc.poll() is None:
            proc.terminate()
            proc.wait(100)
        save('release',dict(exit=proc.returncode,elapsed=time.monotonic()-start,
                             removed=not SOCKET.exists(),completed=len(done)))


if __name__=='__main__':
    initialize()
    require(sys.argv[1:] in (['--imports'],['--offline']),'MODE')
    check() if sys.argv[1]=='--imports' else run()
