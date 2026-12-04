"""Local trusted bootstrap for packaged Qwen3.8 sites.

Only the deployment installs the authority and selects the fixed catalog.
Control RPC cannot create trust, import code, or replace a live binding.
"""
import os
from dataclasses import dataclass
from .catalog import persistent_factories
from ..deployment_authorization import authority_for

@dataclass(frozen=True)
class Bootstrap:
    authority: object
    product_operator: str
    persistent_operator: str

ATTRIBUTE = '_demoncat_qwen38_bootstrap'


def canary_group(names, tokens):
    if names==['quant.batch_shared_scale']:
        if (type(tokens)is not list or not 2<=len(tokens)<=8
                or any(type(p)is not list or len(p)<2 or any(type(x)is not int or x<0 for x in p) for p in tokens)
                or len({tuple(p) for p in tokens})!=len(tokens)):
            raise ValueError('SUITE_BATCH_PROCESSED_CANARY_GROUP_REQUIRED')
        return tokens
    if type(tokens) is not list or len(tokens)<2 or any(type(x) is not int or x<0 for x in tokens):
        raise ValueError('SUITE_ACTUAL_PROCESSED_CANARY_REQUIRED')
    return [tokens]


def bind(worker, *, authority, product_operator, persistent_operator):
    from ..external_persistent_runtime import install_persistent_runtime
    if hasattr(worker, ATTRIBUTE) or hasattr(worker, '_suite_configured'):
        raise ValueError('QWEN38_BOOTSTRAP_ALREADY_BOUND')
    if authority is None or authority_for(worker) is not authority:
        raise PermissionError('QWEN38_TRUSTED_AUTHORITY_REQUIRED')
    for operator in (product_operator, persistent_operator):
        if type(operator) is not str or not operator or authority.authorize_operator(operator, 'qwen38.bootstrap') is not True:
            raise PermissionError('DEPLOYMENT_OPERATOR_NOT_AUTHORIZED')
    if not hasattr(worker, '_demoncat_worker_fault_runtime'):
        install_persistent_runtime(worker, authority=authority, operator=persistent_operator)
    idle(worker)
    setattr(worker, ATTRIBUTE, Bootstrap(authority, product_operator, persistent_operator))
    worker._suite_configured = False
    return dict(status='TRUSTED_BOOTSTRAP_BOUND', qualification_granted=False)


def authorized(worker, operator, action):
    state = getattr(worker, ATTRIBUTE, None)
    if type(state) is not Bootstrap or authority_for(worker) is not state.authority:
        raise PermissionError('QWEN38_TRUSTED_BOOTSTRAP_REQUIRED')
    if operator not in (state.product_operator, state.persistent_operator) or state.authority.authorize_operator(operator, 'qwen38.' + action) is not True:
        raise PermissionError('DEPLOYMENT_OPERATOR_NOT_AUTHORIZED')
    return state


def configure(worker, options, *, operator):
    from ..external_persistent_runtime import register_persistent_site, PersistentSite
    from ..external_provider import register_external_site, ExternalSite, factory_sha256
    from ..deployment_acceptance import observe_deployment
    from ..product_binding import configure_product_profiles
    state = authorized(worker, operator, 'configure')
    authority = state.authority
    action = 'configure'
    if action!='configure' or worker._suite_configured:
        raise ValueError('SUITE_CONFIGURE_EXACTLY_ONCE')
    fields={'mechanisms','censuses','canary_tokens','native_library','native_sha256'}
    if set(options) not in (fields,fields|{'recovery_protocol'}):
        raise ValueError('SUITE_CONFIGURE_FIELDS')
    from ..recovery_policy import policy,AUTO
    recovery_protocol=policy(options.get('recovery_protocol',AUTO))
    idle(worker)
    names=options['mechanisms']
    if type(names) is not list or not names or len(names)!=len(set(names)):
        raise ValueError('SUITE_EXPLICIT_DISTINCT_MECHANISMS_REQUIRED')
    tokens=options['canary_tokens']
    prompts=canary_group(names,tokens)
    actual=observe_deployment(worker,worker.model_runner.model)
    from ..formal_registration import state as formal_state
    formal=formal_state(worker) is not None
    persistent=persistent_factories()
    from .catalog import resolve
    for name in names:resolve(name,persistent)
    from .admission import partition
    from ..formal_registration import environment_assessment
    names,unavailable=partition(names,actual,lambda n:environment_assessment(worker,n) if formal else None)
    worker._suite_unavailable=unavailable
    selected_persistent=set(names)&persistent.keys()
    if selected_persistent:
        census=next((r for r in options['censuses'] if r['rank']==worker.rank),None)
        if census is None:raise ValueError('SUITE_RANK_LOCAL_CENSUS_REQUIRED')
        worker._v2_example_boundary=dict(dedicated_instance=True,accepting=False,inflight=0)
        worker._v2_weight_example_context=dict(census=census,boundary=lambda:dict(worker._v2_example_boundary))
        worker._v2_canary_rows=[];worker._v2_full_trace=True;worker._v2_canary_hook=None
        worker._blue_kv_variants=[n.removeprefix('external.') for n in selected_persistent
            if n.startswith(('external.row14_','external.row40_'))]
    # All names/factories are resolved before any site/profile is installed.
    from .catalog import resolve
    descriptors=[(name,resolve(name,persistent)) for name in names]
    worker._suite_recovery_protocol=recovery_protocol
    profiles={};registrations=[]
    for name,(kind,factory,stage) in descriptors:
        if kind=='persistent':
            region='persistent_kv' if name.startswith(('external.row14_','external.row40_')) else 'persistent_weight'
            registrations.append(register_persistent_site(worker,PersistentSite(name,region,factory,
                factory_sha256(factory),actual),authority=authority,operator=state.persistent_operator))
            continue
        if kind=='external':
            registrations.append(register_external_site(worker,ExternalSite(name,factory,factory_sha256(factory),actual,
                stage=stage,max_generation_tokens=16 if name.startswith('external.row38_') else 4),
                authority=authority,operator=state.product_operator))
        if name.startswith('31.'):
            from .quant31_config import configure
            configure(worker,dict(mechanism=name))
        profiles[name]=dict(mechanism=name,mode='PRODUCT_REGISTERED' if formal else 'PRODUCT_ACCEPTANCE_ONLY',
            canary_prompts=prompts,recovery_protocol=recovery_protocol)
        if kind=='native':
            profiles[name].update(native_library=(options['native_library'],options['native_sha256']),native_source=state.authority.source)
    if profiles:configure_product_profiles(worker,profiles=profiles,authority=authority,operator=state.product_operator)
    worker._suite_mechanisms=tuple(names);worker._suite_persistent=selected_persistent;worker._suite_configured=True
    return dict(rank=worker.rank,pid=os.getpid(),deployment=actual,registrations=registrations,
        mechanisms=names,unavailable=unavailable,status='CONFIGURED_NOT_QUALIFIED')


def idle(worker):
    """Fail closed before a test changes only its selected context."""
    runtime=getattr(worker,'_demoncat_worker_fault_runtime',None)
    if runtime is None:raise ValueError('SUITE_RUNTIME_NOT_INITIALIZED')
    if runtime._leases or runtime._tenants or runtime._census is not None:
        raise ValueError('SUITE_PREVIOUS_RUNTIME_NOT_RELEASED')
    if getattr(worker,'_demoncat_continuous_bindings',{}):
        raise ValueError('SUITE_PREVIOUS_BINDING_NOT_RELEASED')
    if hasattr(worker,'_v2_active_kv_provider') or getattr(worker,'_v2_page_tickets',{}):
        raise ValueError('SUITE_PREVIOUS_KV_OWNERSHIP_REMAINS')
    for obj,names in ((worker,('_effect_raw','_row_trace_hooks','_persistent_census')),
        (worker.model_runner,('execute_model','sample_tokens','_preprocess')),
        (worker.model_runner.model,('compute_logits',))):
        if any(n in vars(obj) for n in names):raise ValueError('SUITE_PREVIOUS_OBSERVER_OR_WRAPPER_REMAINS')
    boundary=getattr(worker,'_v2_example_boundary',{})
    if boundary and (boundary.get('accepting') is not False or boundary.get('inflight')!=0):
        raise ValueError('SUITE_PERSISTENT_BOUNDARY_NOT_DRAINED')
    return dict(rank=worker.rank,pid=os.getpid(),leases=0,owners=0,bindings=0,wrappers=0)


def control(worker, action, payload, *, operator):
    state = authorized(worker, operator, action)
    if type(payload) is not dict:
        raise ValueError('QWEN38_CONTROL_PAYLOAD_REQUIRED')
    if action == 'availability':
        if payload:raise ValueError('QWEN38_AVAILABILITY_NO_OPTIONS')
        return dict(rank=worker.rank,configured=list(getattr(worker,'_suite_mechanisms',())),
            unavailable=getattr(worker,'_suite_unavailable',{}),qualification_granted=False)
    if action == 'select':
        if set(payload) != {'mechanism'} or payload['mechanism'] not in getattr(worker, '_suite_mechanisms', ()):
            raise ValueError('SUITE_MECHANISM_NOT_CONFIGURED')
        proof = idle(worker)
        name = payload['mechanism']
        if name in worker._suite_persistent:
            worker._v2_example_mechanism = name
        worker._suite_active = name
        return dict(proof, mechanism=name)
    if action == 'audit':
        if payload: raise ValueError('SUITE_AUDIT_NO_OPTIONS')
        result=idle(worker)
        from ..formal_registration import audit_environment
        environment=audit_environment(worker)
        if environment is not None:result['environment_admission']=environment
        return result
    if action == 'environment_audit':
        if payload:raise ValueError('QWEN38_ENVIRONMENT_AUDIT_NO_OPTIONS')
        from ..formal_registration import audit_environment
        return audit_environment(worker)
    if action == 'boundary':
        import torch
        from ..serving_context import require
        if set(payload) != {'snapshot', 'owner'}:
            raise ValueError('QWEN38_BOUNDARY_FIELDS')
        snapshot = payload['snapshot']
        require(snapshot['accepting'] is False and snapshot['inflight'] == 0 and snapshot['backend_drained'] is True,
                'V2_EXAMPLE_HOST_DRAIN_REQUIRED')
        torch.npu.current_stream().synchronize()
        worker._v2_example_boundary.update(accepting=False, inflight=0)
        return dict(rank=worker.rank, owner=payload['owner'], inflight=0, device_readers_complete=True)
    if action == 'canary_start':
        if set(payload) - {'phase'}: raise ValueError('QWEN38_CANARY_FIELDS')
        from .canary import trace
        return trace(worker, 'trace_start', dict(phase=payload.get('phase','normal'),
            extra_token_ids=[10,11,12] if worker._v2_example_mechanism == 'external.row12_lm_head_weight' else []))
    if action == 'canary_end':
        if payload: raise ValueError('QWEN38_CANARY_FIELDS')
        from .canary import trace
        from ..serving_context import require
        row = trace(worker, 'trace_stop', {})
        require(len(row['hidden']) == len(row['logits']) == 4, 'V2_FOUR_HIDDEN_LOGITS_STEPS_REQUIRED')
        return dict(rank=worker.rank, all_finite=all(v['finite'] for k in ('hidden','logits') for step in row[k] for v in step),
            output={k:row[k] for k in ('hidden','logits')})
    if action == 'permit':
        from ..deployment_authorization import install_deployment_acceptance_permit
        if set(payload) != {'attempt','source_sha'}: raise ValueError('QWEN38_PERMIT_FIELDS')
        return install_deployment_acceptance_permit(worker, authority=state.authority, operator=operator,
            mechanisms=[worker._v2_example_mechanism], attempt=payload['attempt'],source_manifest_sha256=payload['source_sha'])
    if action == 'cleanup':
        from ..deployment_authorization import remove_deployment_acceptance_permit
        if payload: raise ValueError('QWEN38_CLEANUP_FIELDS')
        remove_deployment_acceptance_permit(worker, authority=state.authority, operator=operator)
        runtime = worker._demoncat_worker_fault_runtime
        return dict(rank=worker.rank, leases=len(runtime._leases), owners=len(runtime._tenants))
    if action == 'finish':
        if payload: raise ValueError('QWEN38_FINISH_FIELDS')
        if worker._v2_canary_hook is not None: worker._v2_canary_hook.remove()
        del worker._v2_canary_hook
        return dict(rank=worker.rank,status='EXAMPLE_OBSERVER_REMOVED')
    raise ValueError('QWEN38_CONTROL_ACTION_UNKNOWN')
