"""Trusted deployment RPC. Profiles are installed by bootstrap, never by users."""
from copy import deepcopy
from .serving_context import require
from .external_context_range import context_limit
from .deployment_authorization import authority_for
from .continuous_binding import (install_continuous_binding, remove_continuous_binding,
                                 current_binding, observe_continuous_warmup)
from fault_injection.product_contract import PRODUCT_CANDIDATES, RequestScope
from .conv20_binding import VARIANTS as CONV20_VARIANTS

from .product_native import MECHANISMS as NATIVE_TRIALS, validate_blue_native_library, validate_blue_native_worker

ATTRIBUTE = '_demoncat_product_profiles'


def configure_product_profiles(worker, *, profiles, authority, operator):
    require(authority_for(worker) is authority and authority.authorize_operator(operator, 'configure_product_profiles') is True,
            'TRUSTED_PRODUCT_DEPLOYMENT_AUTHORITY_REQUIRED')
    require(type(profiles) is dict and profiles and not hasattr(worker, ATTRIBUTE), 'PRODUCT_PROFILES_ALREADY_SET_OR_EMPTY')
    from .approved_external_names import canonical_name
    profiles=deepcopy(profiles)
    for profile in profiles.values():
        if type(profile) is dict:profile['mechanism']=canonical_name(profile.get('mechanism'))
    for name, profile in profiles.items():
        from .external_provider import external_site
        external = external_site(worker, profile.get('mechanism'), validate=True)
        native = profile.get('mechanism') in NATIVE_TRIALS
        fields = {'mechanism', 'canary_prompts', 'mode'} | ({'native_library', 'native_source'} if native else set())
        if 'recovery_protocol' in profile:
            from .recovery_policy import policy
            policy(profile['recovery_protocol']);fields.add('recovery_protocol')
        require(type(name) is str and name and set(profile) == fields
            and (profile['mechanism'] in PRODUCT_CANDIDATES + NATIVE_TRIALS or external is not None)
            and profile['mode'] in ('PRODUCT_ACCEPTANCE_ONLY','PRODUCT_REGISTERED'), 'PRODUCT_PROFILE_NOT_REVIEWED')
        from .formal_registration import environment_assessment
        environment=environment_assessment(worker,profile['mechanism']) if profile['mode']=='PRODUCT_REGISTERED' else None
        if environment and not environment['technical']['applicable']:
            # Keep a visible refused catalog entry, without loading a Native
            # library or attaching anything. Unrelated profiles remain usable.
            continue
        if external is not None and profile['mode']=='PRODUCT_REGISTERED':
            from .formal_registration import registered_for
            registered_for(worker,profile['mechanism'])
        if native:
            validate_blue_native_worker(worker, authority.source, mechanism=profile['mechanism'])
            require(profile['native_source'] == authority.source, 'PRODUCT_NATIVE_SOURCE_MISMATCH')
            validate_blue_native_library(*profile['native_library'], authority.source, worker.model_runner.vllm_config.parallel_config.tensor_parallel_size)
    setattr(worker, ATTRIBUTE, deepcopy(profiles))


def product_binding_rpc(worker, action, payload):
    from .external_provider import external_site
    require(type(payload) is dict, 'PRODUCT_RPC_PAYLOAD_REQUIRED')
    authority = authority_for(worker)
    require(authority is not None and authority.authorize_operator(payload.get('operator'), 'product_binding_rpc') is True,
            'PRODUCT_RPC_OPERATOR_NOT_AUTHORIZED')
    allowed = {'operator', 'profile'} | ({'group_contract', 'scope'} if action == 'attach' else
              {'cursor'} if action == 'status' else {'owner'} if action == 'rollback' else set())
    require(not set(payload) - allowed, 'PRODUCT_RPC_UNKNOWN_FIELD')
    profile = getattr(worker, ATTRIBUTE, {}).get(payload.get('profile'))
    require(profile is not None, 'PRODUCT_PROFILE_UNKNOWN')
    mechanism = profile['mechanism']
    external=external_site(worker,mechanism,validate=True)
    if action == 'capabilities':
        from .external_provider import external_site
        registration=None;issue=None
        if profile['mode']=='PRODUCT_REGISTERED':
            from .product_registration import registered_for
            try:registration=registered_for(worker,mechanism,profile)
            except (ValueError,RuntimeError) as error:issue=str(error)
        from .product_policy import service_range,notices
        from .product_session_identity import session_identity
        deployment_digest=session_identity(worker)
        result = dict(status='PRODUCT_REGISTERED' if registration else 'PRODUCT_REGISTRATION_REFUSED' if issue else 'PRODUCT_CANDIDATE', mechanism=mechanism,
                    mode=profile['mode'], product_qualified=registration is not None,
                    registration_sha256=deployment_digest,
                    admission_record_sha256=registration['record_sha256'] if registration else None,registration_issue=issue,
                    warnings=notices(mechanism),
                    range=service_range(worker) if profile['mode']=='PRODUCT_REGISTERED' else dict(max_context=context_limit(mechanism,external), max_tokens=external.max_generation_tokens if external else 4, max_num_seqs=8 if mechanism=='quant.batch_shared_scale' else 1, single_chunk=True,
                               image_grid=[1,4,4] if mechanism=='17.spatial_padding' or mechanism in CONV20_VARIANTS or external is not None and external.stage=='vision' else None),
                    user_prompt_registry=False, named_variant=mechanism,
                    external_provider=dict(source_sha256=external.source_sha256,qualification_granted=False) if external else None)
        from .environment_admission import annotate_capability
        return annotate_capability(result,worker,mechanism,registration)
    b = current_binding(worker, worker.model_runner.model, mechanism)
    if action == 'rollback':
        # Idempotent for ranks that refused attach. Never remove another owner.
        require(type(payload.get('owner')) is str and payload['owner'], 'PRODUCT_ROLLBACK_OWNER_REQUIRED')
        if b is not None:
            require(b.group['owner'] == payload['owner'], 'PRODUCT_ROLLBACK_OWNER_MISMATCH')
            require(not b.leases, 'PRODUCT_ROLLBACK_RUNTIME_LEASES_REMAIN')
            if b.warmup_request is not None:
                b.warmup_request.close()
                b.warmup_request = None
            remove_continuous_binding(worker, mechanism)
        return dict(status='PRODUCT_BINDING_ROLLED_BACK', owner=payload['owner'], resources_zero=True)
    if action == 'attach':
        native_identity=None
        scope = RequestScope(**payload['scope'])
        registration=None
        if profile['mode']=='PRODUCT_REGISTERED':
            from .product_registration import registered_for
            registration=registered_for(worker,mechanism,profile)
        if mechanism=='15.alias_detach':
            require(worker.model_runner.vllm_config.parallel_config.tensor_parallel_size == 2,
                    'ALIAS15_TP2_ACCEPTANCE_ONLY')
            # Reuse observed device/CANN identity checks; no Native library is used.
            alias_identity = validate_blue_native_worker(worker, authority.source, mechanism=mechanism)
        if mechanism=='33.paged_decode':
            from fault_injection.environment import _live_soc
            soc,source=_live_soc()
            require(soc is not None and soc['family']=='A2' and soc['observed_name']=='Ascend910B4',
                'PRODUCT33_REQUIRES_REVIEWED_A2_LAUNCH_A3_NOT_ADMITTED')
        if mechanism in NATIVE_TRIALS:
            native_identity=validate_blue_native_worker(worker, authority.source, mechanism=mechanism)
            require(profile['native_source'] == authority.source, 'PRODUCT_NATIVE_SOURCE_MISMATCH')
        result = install_continuous_binding(worker, mechanism=mechanism, prompts=profile['canary_prompts'],
                                            group_contract=payload['group_contract'], native_library=profile.get('native_library'),
                                            paged_partition=(512,256) if mechanism=='33.paged_decode' else None)
        b = current_binding(worker, worker.model_runner.model, mechanism)
        if mechanism == '15.alias_detach':b.alias_runtime_identity=alias_identity
        if mechanism in NATIVE_TRIALS:b.native_runtime_identity=native_identity
        b.product = dict(mode=profile['mode'], scope=dict(mode=scope.mode),
                         profile=payload['profile'])
        from .recovery_policy import AUTO
        b.product['recovery_protocol']=profile.get('recovery_protocol',AUTO)
        if registration:b.product['registration_sha256']=registration['record_sha256']
        external=external_site(worker,mechanism)
        result = dict(result, product_mode=True, mode=profile['mode'], registration_sha256=registration['record_sha256'] if registration else None,
                    external_source_sha256=external.source_sha256 if external else None,recovery_protocol=b.product['recovery_protocol'])
        if registration and 'environment_admission' in registration:
            result['environment_admission']=deepcopy(registration['environment_admission'])
        return result
    require(b is not None and b.product is not None, 'PRODUCT_BINDING_NOT_ATTACHED')
    if action == 'arm_canary':
        from .product_observer import make_automatic_observer
        require(not b.leases and b.warmup_request is None and len(b.warmups)<6, 'PRODUCT_CANARY_IDLE_BUDGET')
        b.warmup_request=make_automatic_observer(b,canary=True)
        b.warmup_request.install()
        return dict(status='CANARY_OBSERVER_ARMED',rank=b.identity['rank'])
    if action == 'canary':
        refusal=getattr(b.warmup_request,'control_refusal',None)
        require(refusal is None,refusal)
        require(b.warmup_request is not None and b.warmup_request.completed_canary, 'PRODUCT_CANARY_NOT_OBSERVED')
        b.warmup_request.close();b.warmup_request=None
        return dict(rank=b.identity['rank'],warmup_valid=b.warmup_valid,attempts=len(b.warmups),
                    observations=deepcopy(b.warmups),qualification_granted=False)
    if action == 'status':
        runtime=getattr(worker,'_demoncat_worker_fault_runtime',None)
        lease=getattr(runtime,'_leases',{}).get(mechanism)
        observer=getattr(getattr(lease,'provider',None),'observer',None)
        require(observer is not None,'PRODUCT_OBSERVER_NOT_ENABLED')
        cursor=payload.get('cursor',0)
        require(type(cursor) is int and 0<=cursor<=len(observer.records),'PRODUCT_STATUS_CURSOR_INVALID')
        rows=deepcopy(observer.records[cursor:cursor+1])
        return dict(rank=b.identity['rank'],requests=rows,cursor=cursor+len(rows),
                    more=cursor+len(rows)<len(observer.records),active_request_id=next(iter(observer.states),None) if hasattr(observer,'states') else observer.session.ids[0] if observer.session else None,
                    failure=observer.error)
    if action == 'reset_canary_observer':
        require(not b.leases and b.warmup_request is None, 'PRODUCT_CANARY_REQUIRES_RELEASED_OWNER')
        b.warmups.clear()
        return dict(status='CANARY_OBSERVER_RESET')
    if action == 'detach':
        remove_continuous_binding(worker, mechanism)
        return dict(status='PRODUCT_BINDING_REMOVED')
    raise ValueError('PRODUCT_RPC_ACTION_NOT_SUPPORTED')
