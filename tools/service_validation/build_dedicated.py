"""Seal the dual-engine validation separately from the read-only discovery inputs."""
from pathlib import Path
from zipfile import ZipFile
import json
from .build_discovery import HERE, D, TOOLS, write, pack, fixtures, digest, tokenizer


def stage(dest,artifact,*,model='q4',tokenizer_root=None,paired_control=False,api_count=None,combined=False,bound_cycles=False,model_file=None,quant_delta=False,text_delta=False,cache_delta=False,route_delta=False,tail_delta=False,roles_delta=False,attention_delta=False,visual_delta=False,tp_sum=False,tp_profile=False,quant_sample=False,quant_rounding=False,quant_fixed=False,gate_gain=False,route_fixed=False,
          reload_control=False,qsa_production=False,qsa_readers=False,qsa_boundary=False,qsa_plain=False,grouped_scale=False,grouped_activation=False,grouped_reference=False,grouped_plain=False,reload_trace=False,v41_queries=False,snapshots=False,shared_reference=False,shared_snapshots=False,shared_inputs=False,w13_snapshots=False,ep_w13=False,ep_inputs=False,ep_packets=False,ep_shared=False,ep_all=False,v41_batched=False,shared_batched=False,ep_previous=False,routed_batched=False,shared_direct=False,routed_direct=False,dp_queries=False,ep_stack=False,ep_routes=False,route_waves=False,route_control=False,dp_scales=False,dp_weight_layers=None,stack_shared_only=False,qsa_shared_only=False,kv_address=False,kv_plain=False,dp_text=False,text_control=False,dp_cache=False,dp_roles=False,dp_attention=False,individual_only=False,attention_plain=False,saturation_soak=False,norm_only=False,predecessor_only=False,tp_head=False):
    if type(tp_head) is not bool or tp_head and (model!='q4' or type(api_count) is not int or api_count!=1):
        raise ValueError('HEAD_SINGLE_SCOPE')
    if type(norm_only) is not bool or norm_only and (
            dp_text is not True or text_control or model!='q4' or type(api_count) is not int or api_count!=1):
        raise ValueError('NORM_ONLY_SCOPE')
    if type(attention_plain) is not bool or attention_plain and (
            dp_attention is not True or text_control or model!='q4' or api_count!=1):
        raise ValueError('ATTENTION_PLAIN_SCOPE')
    if type(text_control) is not bool or text_control and not (dp_text is True or dp_attention is True):
        raise ValueError('TEXT_CONTROL_SCOPE')
    if type(stack_shared_only) is not bool or stack_shared_only and not (model=='q4' and ep_stack is True):
        raise ValueError('STACK_SHARED_SCOPE')
    if type(routed_direct) is not bool or routed_direct and not (model=='v41' and routed_batched):
        raise ValueError('ROUTED_DIRECT_SCOPE')
    if type(shared_direct) is not bool or shared_direct and not (model=='v41' and shared_batched):
        raise ValueError('SHARED_DIRECT_SCOPE')
    if model not in ('q4','v41') or (model=='v41') != (tokenizer_root is not None):
        raise ValueError('DEDICATED_PROFILE')
    protocols = dict(zip(('v41-snapshots' if model=='v41' else 'qsa-snapshots','qsa-production','qsa-readers','qsa-boundary','qsa-plain','q4-grouped-scale','q4-grouped-activation','q4-grouped-reference','q4-grouped-plain','v41-queries','v41-shared-reference','v41-shared-snapshots','v41-shared-inputs','q4-w13-snapshots','q4-ep-w13-snapshots','v41-ep-inputs','q4-ep-inputs','q4-ep-shared','q4-ep-all','v41-batched-queries','v41-batched-shared','q4-ep-previous','v41-batched-routed','q4-dp-queries','q4-ep-stack','q4-ep-routes','q4-dp-scales','q4-dp-persistent'),
                         (snapshots,qsa_production,qsa_readers,qsa_boundary,qsa_plain,grouped_scale,grouped_activation,grouped_reference,grouped_plain,v41_queries,shared_reference,shared_snapshots,shared_inputs,w13_snapshots,ep_w13,ep_inputs,ep_packets,ep_shared,ep_all,v41_batched,shared_batched,ep_previous,routed_batched,dp_queries,ep_stack,ep_routes,dp_scales,dp_weight_layers is not None),strict=True))
    protocols['q4-dp-text']=dp_text
    protocols['q4-dp-cache']=dp_cache
    protocols['q4-dp-roles']=dp_roles
    protocols['q4-dp-attention']=dp_attention
    protocols['q4-combined']=combined
    if not all(type(x) is bool for x in protocols.values()) or sum(protocols.values())>1:
        raise ValueError('QSA_PROTOCOL')
    projection = next((name for name,on in protocols.items() if on),None)
    if type(bound_cycles) is not bool or bound_cycles and (
            not combined or saturation_soak or model!='q4' or type(api_count) is not int or api_count!=1
            or individual_only or qsa_shared_only or stack_shared_only or route_waves or route_control
            or quant_sample or quant_rounding or quant_fixed or route_fixed or gate_gain):
        raise ValueError('BOUND_CYCLES_SCOPE')
    deltas=(text_delta,quant_delta,cache_delta,route_delta,tail_delta,roles_delta,attention_delta,visual_delta)
    if (not all(type(x) is bool for x in deltas) or sum(deltas)>1
            or any(deltas) and (not bound_cycles or model_file is None)):
        raise ValueError('BOUND_QUANT_RELEASE')
    if combined and not (saturation_soak or bound_cycles):
        raise ValueError('COMBINED_CONTINUITY_REQUIRED')
    if type(saturation_soak) is not bool or saturation_soak and (
            projection not in ('q4-dp-queries','q4-ep-stack','q4-combined') or model!='q4' or api_count!=1
            or individual_only or qsa_shared_only or stack_shared_only or route_waves or route_control
            or quant_sample or quant_rounding or quant_fixed or route_fixed or gate_gain):
        raise ValueError('SATURATION_SOAK_SCOPE')
    if type(individual_only) is not bool or individual_only and (
            projection not in ('q4-dp-queries','q4-ep-stack') or model!='q4' or api_count!=1
            or qsa_shared_only or stack_shared_only or route_waves or route_control
            or quant_sample or quant_rounding or quant_fixed or route_fixed or gate_gain):
        raise ValueError('INDIVIDUAL_PROFILE')
    if type(predecessor_only) is not bool or predecessor_only and (
            projection != 'qsa-readers' or model!='q4' or api_count!=1
            or individual_only or qsa_shared_only or saturation_soak or quant_sample or
            quant_rounding or quant_fixed or route_fixed or gate_gain or norm_only):
        raise ValueError('PREDECESSOR_SCOPE')
    if type(qsa_shared_only) is not bool or qsa_shared_only and (
            projection != 'q4-dp-queries' or model!='q4' or api_count!=1
            or quant_sample or quant_rounding or quant_fixed or route_fixed or gate_gain):
        raise ValueError('QSA_SHARED_SCOPE')
    if type(route_fixed) is not bool or route_fixed and (
            projection != 'q4-ep-stack' or model != 'q4' or api_count != 1 or stack_shared_only
            or gate_gain or quant_rounding or quant_sample or quant_fixed):
        raise ValueError('ROUTE_FIXED_PROFILE')
    if type(gate_gain) is not bool or gate_gain and (
            projection != 'v41-batched-shared' or model != 'v41' or shared_direct
            or quant_rounding or quant_sample or quant_fixed):
        raise ValueError('GAIN_PROFILE')
    if type(quant_fixed) is not bool or quant_fixed and (quant_sample or quant_rounding):
        raise ValueError('FIXED_PROFILE')
    if type(quant_sample) is not bool or (quant_sample or quant_fixed) and (
            projection not in ('q4-dp-queries','v41-batched-queries','v41-batched-shared',
                               'v41-batched-routed','q4-ep-stack')
            or shared_direct or routed_direct or stack_shared_only):
        raise ValueError('NUMERIC_PROFILE')
    if type(quant_rounding) is not bool or quant_rounding and (
            quant_sample or projection != 'v41-batched-queries' or model != 'v41'):
        raise ValueError('ROUNDING_PROFILE')
    if type(kv_plain) is not bool or kv_plain and (projection or kv_address or model!='q4'
            or api_count!=1 or paired_control or tp_sum or tp_profile or reload_control):
        raise ValueError('KV_PLAIN_SCOPE')
    if type(route_control) is not bool or route_control and not route_waves:
        raise ValueError('ROUTE_CONTROL_PROFILE')
    if type(route_waves) is not bool or route_waves and not ep_routes:
        raise ValueError('ROUTE_WAVES_PROFILE')
    if ep_routes and (model!='q4' or api_count!=1):
        raise ValueError('EP_ROUTE_PROFILE')
    ep_packets=ep_packets or ep_shared or ep_all or ep_previous or ep_stack or ep_routes or combined
    if dp_weight_layers is not None:
        if model!='q4' or api_count!=1:
            raise ValueError('QSA_WEIGHT_PROFILE')
        from fault_injection.b3.service_qsa_replicas import weight_subset
        weight_subset(dp_weight_layers)
    dp_queries=dp_queries or dp_scales or dp_weight_layers is not None
    snapshots=snapshots or dp_scales or dp_weight_layers is not None
    if dp_queries or ep_packets or dp_text or dp_cache or dp_roles or dp_attention:
        # Detect unexported development scopes before uploading an installation.
        source=(HERE/'dedicated_entry.sh').read_text(encoding='utf-8')
        expected='"$protocol" == '+projection+' '
        if not any(expected in line and 'q4-ep-w13-snapshots' in line for line in source.splitlines()):
            raise ValueError('EP_TASK_NOT_EXPORTED')
    if v41_batched or shared_batched or routed_batched:
        if '"$protocol" == '+projection+' ' not in (HERE/'dedicated_entry.sh').read_text(encoding='utf-8'):
            raise ValueError('BATCH_TASK_NOT_EXPORTED')
        v41_queries=v41_queries or v41_batched
        shared_inputs=shared_inputs or shared_batched
        ep_inputs=ep_inputs or routed_batched
    w13_snapshots=w13_snapshots or ep_w13
    if w13_snapshots and model!='q4':
        raise ValueError('W13_PROFILE')
    shared_inputs = shared_inputs or ep_inputs
    snapshots = snapshots or shared_snapshots or w13_snapshots
    if shared_snapshots and model!='v41':
        raise ValueError('SHARED_SNAPSHOT_PROFILE')
    if shared_inputs or v41_queries or shared_reference or (snapshots and model=='v41'):
        if model!='v41' or api_count is not None or paired_control or tp_sum or tp_profile or reload_control:
            raise ValueError('V41_QUERY_PROTOCOL')
    elif (projection and
            (model!='q4' or api_count!=1 or paired_control or tp_sum or tp_profile or reload_control)):
        raise ValueError('QSA_PRODUCER_PROTOCOL')
    if type(kv_address) is not bool or kv_address and (
            projection or reload_control or paired_control or tp_sum or tp_profile or
            (model=='q4' and api_count!=1) or (model=='v41' and api_count is not None)):
        raise ValueError('KV_ADDRESS_SCOPE')
    if type(reload_trace) is not bool or reload_trace and reload_control is not True:
        raise ValueError('RELOAD_DIAGNOSTIC_SCOPE')
    if type(reload_control) is not bool or (reload_control and
            (model!='q4' or api_count!=1 or paired_control or tp_sum or tp_profile)):
        raise ValueError('RELOAD_REHEARSAL_ONLY')
    if type(tp_sum) is not bool or tp_sum and (paired_control or (model=='q4' and api_count!=1)):
        raise ValueError('TP_TRIAL_SCOPE')
    if type(tp_profile) is not bool or tp_profile and not tp_sum:
        raise ValueError('TP_PROFILE_SCOPE')
    if paired_control and model!='q4':
        raise ValueError('CONTROL_SCOPE')
    if api_count is not None and (type(api_count) is not int or api_count not in (1,2)
                                  or paired_control or model!='q4'):
        raise ValueError('API_COUNT')
    build=json.loads((artifact/'build.json').read_bytes())
    wheel=artifact/build['wheel']
    if (wheel.parent!=artifact or build['clean_builds']!=2 or build['qualification_granted']
            or digest(wheel.read_bytes())!=build['sha256']):
        raise ValueError('DEDICATED_BUILD')
    with ZipFile(wheel) as z:
        for module in ('service_dedicated','service_dedicated_worker','service_dedicated_gate'):
            if 'dcatpfi_tools/'+module+'.py' not in z.namelist():
                raise ValueError('DEDICATED_MODULE')
        if kv_address:
            for module in ('service_kv_address','service_qsa_state','service_swa_write',
                           'service_qsa_cache','service_v41_cache','service_catalogue'):
                path='fault_injection/b3/'+module+'.py'
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('KV_ADDRESS_DRIFT_'+path)
        if tp_sum:
            for module in ('service_tp_operand','service_tp_receipt','service_tp_site','service_tp_sum','service_tp_trace'):
                if 'fault_injection/b3/'+module+'.py' not in z.namelist():
                    raise ValueError('DEDICATED_TP_MODULE')
        if (quant_sample or quant_rounding or quant_fixed or gate_gain or route_fixed) and 'dcatpfi_tools/service_projection_measurement.py' not in z.namelist():
            raise ValueError('MISSING_NUMERIC_PROBE')
        if (quant_fixed or quant_sample or route_fixed) and projection in ('v41-batched-routed','q4-ep-stack') and (
                'dcatpfi_tools/service_routed_measurement.py' not in z.namelist()):
            raise ValueError('ROUTED_MEASUREMENT_MODULE')
        if tp_profile and 'dcatpfi_tools/service_tp_measurement.py' not in z.namelist():
            raise ValueError('TP_PROFILE_MODULE')
        if reload_trace:
            path='dcatpfi_tools/service_reload_probe.py'
            if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                raise ValueError('RELOAD_TRACE_DRIFT')
        if reload_control:
            for path in ('fault_injection/b3/projection_targets.json',
                         'fault_injection/b3/service_reload_evidence.py',
                         'dcatpfi_tools/service_reload_control.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('RELOAD_DRIFT_'+path)
        if dp_cache:
            for src in ('service_cache_replica','service_qsa_cache','service_qsa_state','service_qsa_pages',
                        'service_alias','service_gdn','service_tail','service_kv_address','service_catalogue'):
                path='fault_injection/b3/'+src+'.py'
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('CACHE_SOURCE_DRIFT_'+src)
        if dp_roles:
            for src in ('service_local_roles','service_gate','service_gate_call','service_gate_ops',
                        'service_mlp','service_expert_ops','service_sampling','service_sampling_ops',
                        'service_sampling_site','service_sampling_cdf','service_catalogue'):
                path='fault_injection/b3/'+src+'.py'
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('ROLES_SOURCE_DRIFT_'+src)
        if dp_attention:
            for src in ('service_attention_replica','service_q4_row_extent','service_local_roles','service_destination',
                        'service_destination_site','service_destination_group','service_destination_ops',
                        'service_destination_read','service_replay','service_replay_step',
                        'service_replay_pages','service_replay_ops','service_replay_site','service_catalogue'):
                path='fault_injection/b3/'+src+'.py'
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('ATTENTION_SOURCE_DRIFT_'+src)
        if dp_text or dp_cache or dp_roles or dp_attention:
            plan=('fault_injection/b3/service_composite.py','fault_injection/b3/service_text_plan.py') if norm_only else ()
            for path in ('fault_injection/b3/service_text_replica.py','fault_injection/b3/service_prepared_text.py',
                         'fault_injection/b3/service_text.py','fault_injection/b3/service_position_ops.py',
                         'dcatpfi_tools/service_dedicated.py','dcatpfi_tools/service_dedicated_worker.py',*plan):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('DP_TEXT_DRIFT_'+path)
        if combined:
            for path in ('fault_injection/b3/service_combined_scope.py','fault_injection/b3/service_combined_session.py',
                         'dcatpfi_tools/service_combined.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('COMBINED_DRIFT_'+path)
        if dp_queries or combined:
            for path in ('fault_injection/b3/service_qsa_replicas.py','fault_injection/b3/service_qsa_prebound.py',
                         'fault_injection/b3/service_qsa_production.py','fault_injection/b3/service_snapshot_ownership.py',
                         'dcatpfi_tools/service_dedicated.py','dcatpfi_tools/service_dedicated_worker.py',
                         'dcatpfi_tools/service_control.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('DP_QUERY_DRIFT_'+path)
        if ep_routes or route_delta:
            for path in ('dcatpfi_tools/service_ep_route.py','dcatpfi_tools/service_ep_route_call.py',
                         'dcatpfi_tools/service_ep_gather_step.py','dcatpfi_tools/service_ep_gather_return.py',
                         'fault_injection/b3/service_dispatch_ops.py','fault_injection/b3/service_catalogue.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('EP_ROUTE_DRIFT_'+path)
        if ep_stack or combined:
            for path in ('fault_injection/b3/service_expert_layers.py',
                         'dcatpfi_tools/service_ep_scale.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('EP_LAYER_DRIFT_'+path)
        if ep_packets:
            for path in ('dcatpfi_tools/service_ep_frames.py','dcatpfi_tools/service_ep_temporary.py',
                         'fault_injection/b3/service_routed_inputs.py','fault_injection/b3/readonly_v2_rows.py',
                         'fault_injection/b3/service_expert_shared.py','fault_injection/b3/quant_squeeze.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('EP_PACKET_DRIFT_'+path)
        if ep_w13 or ep_packets:
            for path in ('fault_injection/b3/service_snapshot_ownership.py',
                         'fault_injection/b3/service_expert_ownership.py',
                         'fault_injection/b3/service_expert_join.py',
                         'fault_injection/b3/service_expert_replica.py',
                         'dcatpfi_tools/service_ep_scale.py',
                         'dcatpfi_tools/service_ep_observer.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('EP_BINDING_DRIFT_'+path)
        if grouped_scale or grouped_activation or grouped_reference or w13_snapshots or ep_packets:
            extra=('service_expert_w13.py','service_expert_encoding.py') if w13_snapshots else ()
            for filename in (*extra,'service_expert_binding.py','service_expert_reads.py',
                             'service_reader_bindings.py','service_catalogue.py',
                             'service_group_reference.py','service_expert_packets.py','service_projection_grouped.py','service_projection.py','primitives.py'):
                path='fault_injection/b3/'+filename
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('GROUPED_SCALE_DRIFT_'+path)
        if snapshots:
            for filename in ('service_projection_snapshots.py','service_snapshot_budget.py','service_snapshot_ballot.py','service_projection.py','storage.py','service_projection_plan.py'):
                path='fault_injection/b3/'+filename
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('SNAPSHOT_DRIFT_'+path)
        if ep_inputs:
            for path in ('dcatpfi_tools/service_ep_inputs.py','fault_injection/b3/service_routed_inputs.py',
                         'fault_injection/b3/service_expert_binding.py','fault_injection/b3/service_moe.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('EP_READER_DRIFT_'+path)
        if shared_reference or ep_inputs:
            for path in ('dcatpfi_tools/service_ep_reference.py','dcatpfi_tools/service_ep_scale.py',
                         'fault_injection/b3/service_expert_storage.py','fault_injection/b3/service_dispatch_ops.py',
                         'fault_injection/b3/service_projection_grouped.py'):
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('V41_ROUTED_DRIFT_'+path)
        if shared_reference or shared_snapshots or shared_inputs:
            extra=('service_shared_prebound.py',) if shared_snapshots or shared_inputs else ()
            if shared_inputs:
                extra+=('service_shared_inputs.py','service_expert_packets.py','primitives.py')
            for filename in ('service_shared_projection.py','service_shared_reference.py','service_v41_rows.py',*extra):
                path='fault_injection/b3/'+filename
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('V41_SHARED_DRIFT_'+filename)
        if shared_inputs or v41_queries or shared_reference or (snapshots and model=='v41'):
            for filename in ('service_v41_prebound.py','service_v41_links.py','service_v41_production.py',
                             'service_projection_binding.py','service_worker.py'):
                path='fault_injection/b3/'+filename
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('V41_TRACE_DRIFT_'+filename)
        if projection and not (dp_text or dp_cache or dp_roles or dp_attention):
            for filename in ('projection_targets.json','service_qsa_prebound.py','service_qsa_production.py',
                             'service_projection_dispatch.py','service_projection_events.py','service_projection_readers.py'):
                path='fault_injection/b3/'+filename
                if z.namelist().count(path)!=1 or z.read(path)!=(TOOLS.parent/path).read_bytes():
                    raise ValueError('QSA_PRODUCER_DRIFT_'+path)
        if tp_head and (b"'q4-tp-head'" not in z.read('dcatpfi_tools/service_dedicated_worker.py')
                        or 'fault_injection/b3/service_head_replica.py' not in z.namelist()):
            raise ValueError('HEAD_SINGLE_ENTRY')
        if model=='v41' or tp_head or tp_sum or reload_control or projection:
            module='service_dedicated_single'
            if 'dcatpfi_tools/'+module+'.py' not in z.namelist():
                raise ValueError('DEDICATED_MODULE')
    tokens=tokenizer(tokenizer_root) if tokenizer_root is not None else {}
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in tokens.items():
        write(dest/name,data)
    for p in (D/'service_window20.py',D/'d032_window19.py',D/'q4_field17.py',
              TOOLS/'card_scan.py',TOOLS/'p3_docker_inventory.py',HERE/'visual_cases.py',
              HERE/'visual_discovery.py', HERE/'replica_resources.py', HERE/'replica_cold.py',
              *((HERE/'combined_trial.py',) if combined else ()),
              HERE/'dedicated_entry.sh',HERE/'dedicated_trial.py',wheel,artifact/'build.json'):
        data=p.read_bytes()
        if p.suffix=='.py':
            compile(data,p.name,'exec')
        if p.suffix=='.sh' and b'\r' in data:
            raise ValueError('SHELL_FORMAT')
        write(dest/p.name,data)
    profile=dict(model=model,operation='dedicated-visual')
    if api_count is not None:
        profile['api_count']=api_count
    if kv_address:
        profile['protocol']='kv-address'
    if tp_sum:
        profile['protocol']='tp-sum'
    if tp_profile:
        profile['measurement']='tp-profiler'
    if route_fixed:
        profile['measurement']='projection-w13-fixed-check-v1'
    if gate_gain:
        profile['measurement']='projection-gate-gain-v1'
    if quant_fixed:
        profile['measurement']='projection-fixed-scale-v1'
    if quant_sample:
        profile['measurement']='projection-numeric-v1'
    if quant_rounding:
        profile['measurement']='projection-shared-rounding-v1'
    if reload_control:
        profile['protocol']='projection-reload'
        if reload_trace:
            profile['diagnostic']='kernel-phases-v2'
    if projection:
        profile['protocol']=projection
        if dp_weight_layers is not None:
            profile['weight_layers']=dp_weight_layers
    if paired_control:
        profile['protocol']='paired-control'
    if kv_plain:
        profile['protocol']='q4-address-plain'
    if attention_plain:
        if profile!=dict(model='q4',operation='dedicated-visual',protocol='q4-dp-attention',api_count=1):
            raise ValueError('ATTENTION_PLAIN_PROFILE')
        profile['protocol']='q4-dp-attention-plain'
    if qsa_plain or grouped_plain or kv_plain or attention_plain:
        data=(HERE/'qsa_plain.py').read_bytes()
        compile(data,'qsa_plain.py','exec')
        write(dest/'qsa_plain.py',data)
    if shared_direct:
        from .visual_cases import DIRECT
        profile['exercise']=DIRECT
    if routed_direct:
        from .visual_cases import ROUTED_DIRECT
        profile['exercise']=ROUTED_DIRECT
    if bound_cycles:
        from .visual_cases import BOUND_CYCLES, QUANT_DELTA, TEXT_DELTA, CACHE_DELTA, ROUTE_DELTA, ROUTE_WAVES, TAIL_DELTA, ROLES_DELTA, ATTENTION_DELTA, VISUAL_DELTA
        if profile!=dict(model='q4',operation='dedicated-visual',api_count=1,protocol='q4-combined'):
            raise ValueError('BOUND_CYCLES_PROFILE')
        if route_delta:
            profile['route_waves']=ROUTE_WAVES
        profile['exercise']=VISUAL_DELTA if visual_delta else ATTENTION_DELTA if attention_delta else ROLES_DELTA if roles_delta else TAIL_DELTA if tail_delta else ROUTE_DELTA if route_delta else CACHE_DELTA if cache_delta else TEXT_DELTA if text_delta else QUANT_DELTA if quant_delta else BOUND_CYCLES
    if saturation_soak:
        from .visual_cases import SATURATION_SOAK
        if set(profile)!={'model','api_count','operation','protocol'}:
            raise ValueError('SATURATION_SOAK_PROFILE')
        profile['exercise']=SATURATION_SOAK
    if individual_only:
        from .visual_cases import QSA_INDIVIDUAL,STACK_INDIVIDUAL
        profile['exercise']=QSA_INDIVIDUAL if dp_queries else STACK_INDIVIDUAL
    if predecessor_only:
        for filename in ('dcat_qsa_observer.py','qsa_scale_trial.py','qsa_scale_window.py'):
            content=(HERE/filename).read_bytes()
            compile(content,filename,'exec')
            write(dest/filename,content)
        from .visual_cases import QSA_PREDECESSOR
        profile['exercise']=QSA_PREDECESSOR
    if qsa_shared_only:
        from .visual_cases import QSA_SHARED
        profile['exercise']=QSA_SHARED
    if stack_shared_only:
        from .visual_cases import STACK_SHARED
        profile['exercise']=STACK_SHARED
    if route_waves:
        from .visual_cases import ROUTE_WAVES
        if projection!='q4-ep-routes' or 'measurement' in profile or 'exercise' in profile:
            raise ValueError('ROUTE_WAVES_PROFILE')
        profile['route_waves']=ROUTE_WAVES
        if route_control:
            profile['route_control']='no-grant.1'
    if text_control:
        expected='q4-dp-attention' if dp_attention else 'q4-dp-text'
        if profile!=dict(model='q4',operation='dedicated-visual',protocol=expected,api_count=1):
            raise ValueError('TEXT_CONTROL_PROFILE')
        profile['text_control']='no-grant.1'
    if norm_only:
        from .visual_cases import NORM_ONLY
        profile['exercise']=NORM_ONLY
    if model_file is not None:
        if not bound_cycles:
            raise ValueError('MODEL_RELEASE_SCOPE')
        raw=Path(model_file).read_bytes()
        if not 0<len(raw)<=1024**2:
            raise ValueError('MODEL_RELEASE_SIZE')
        write(dest/'q4.model.json',raw)
        write(dest/'model.sha256',(digest(raw)+'\n').encode())
    if tp_head:
        if profile!=dict(model='q4',operation='dedicated-visual',api_count=1):
            raise ValueError('HEAD_SINGLE_CONFLICT')
        profile['protocol']='q4-tp-head'
    write(dest/'profile.json',pack(profile))
    write(dest/'images.json',pack(fixtures()))
    files={p.name:digest(p.read_bytes()) for p in sorted(dest.iterdir())}
    raw=pack(files)
    write(dest/'inputs.json',raw)
    files['inputs.json']=digest(raw)
    write(dest/'SHA256SUMS',''.join(h+'  '+f+'\n' for f,h in sorted(files.items())).encode())
    print(build['sha256'],digest(raw))
