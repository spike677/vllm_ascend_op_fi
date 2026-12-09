"""Mandatory shared-contract gate for the dedicated v1.1 Worker entry.

The store is created in the Worker from live metadata. No RPC accepts a PASS
record, target address, role override or validation receipt. Contract adapters
populate this single store in process; an unfinished adapter remains unknown.
"""
import uuid

from .capability_inventory import build_inventory, collect_topology, stored
from .contract_survey import environment_identity
from .deployment_bindings import DeploymentBindings
from .environment import fingerprint
from .recipes import RECIPES, recipe


def create_store(worker, *, boot_id=None):
    runner = worker.model_runner
    environment = environment_identity(worker)
    runtime_config = stored(stored(stored(runner, 'vllm_config'), 'model_config'), 'hf_config')
    inventory = build_inventory(runner.model, environment=environment,
        topology=collect_topology(worker), runtime_config=runtime_config)
    return DeploymentBindings(environment, inventory, boot_id or uuid.uuid4().hex)


def before_enable(runtime, name, owner, generation, control_contract):
    """All ranks agree before owner assignment, allocation, hooks or writes.

Local inspection errors become refusal metadata so a peer does not enter a
collective alone. A missing peer or exchange failure never permits a write.
"""
    store = runtime.contract_store
    reason = None
    try:
        from .control_contract import validate
        _, digest = recipe(name)
        validate(runtime, control_contract, digest=digest)
        if runtime.readonly or runtime.quarantined or runtime.owner is not None:
            raise ValueError('CONTRACT_RUNTIME_NOT_IDLE')
        if not isinstance(owner, str) or not owner or type(generation) is not int or generation <= runtime.generation:
            raise ValueError('B3_OWNER_GENERATION_REQUIRED')
        runtime._identity_current()
        from .module_contracts import check_bound
        check_bound(runtime)
        from .quant_contracts import check_bound as quant_check_bound
        quant_check_bound(runtime)
        from .parameter_contracts import check_bound as parameter_check_bound
        parameter_check_bound(runtime)
        from .logits_contracts import check_bound as logits_check_bound
        logits_check_bound(runtime)
        from .vision_contracts import check_bound as vision_check_bound
        vision_check_bound(runtime)
        from .rope_contracts import check_bound as rope_check_bound
        rope_check_bound(runtime)
        from .sampling_contracts import check_bound as sampling_check_bound
        sampling_check_bound(runtime)
        from .collective_contracts import check_bound as collective_check_bound
        collective_check_bound(runtime)
        from .native_collective_contracts import check_bound as native_collective_check_bound
        native_collective_check_bound(runtime)
        from .native_row26_contracts import check_bound as native_row26_check_bound
        native_row26_check_bound(runtime)
        from .native_input_contracts import check_bound as native_input_check_bound
        native_input_check_bound(runtime)
        from .native_tail_binding import check_bound as native_tail_check_bound
        native_tail_check_bound(runtime)
        from .kv_release_contracts import check_bound as release_check_bound
        release_check_bound(runtime)
        from .attention_binding import check_bound as attention_check_bound
        attention_check_bound(runtime)
        from .attention_alias_binding import check_bound as alias_check_bound
        alias_check_bound(runtime)
        from .kv_backend_binding import check_bound as kv_check_bound
        kv_check_bound(runtime)
        from .kv_misdirect_binding import check_bound as misdirect_check_bound
        misdirect_check_bound(runtime)
        from .pre_rope_binding import check_bound as pre_rope_check_bound
        pre_rope_check_bound(runtime)
        if store.foundation()['status'] == 'PASS':
            from .foundation_binding import current
            try:
                current(runtime)
            except Exception as error:
                for cid in ('C23','C36','C37','C38'):
                    store.observe_failure(cid,str(error) or type(error).__name__)
                raise
        if store.boot_id != runtime.boot_id:
            raise ValueError('CONTRACT_WORKER_BOOT_CHANGED')
        group = store.inventory['topology']['tp']
        if (group['status'] != 'known' or tuple(group['value']['members']) != runtime.group.members
                or group['value']['rank'] != runtime.rank):
            raise ValueError('CONTRACT_RUNTIME_GROUP_CHANGED')
        state = store.recipe_state(name, RECIPES[name])
        if not state['allowed']:
            reason = state['reason'] + ':' + ','.join(state['blocking_contracts'])
    except Exception as error:
        reason = str(error) or type(error).__name__
    definition_sha = fingerprint(RECIPES.get(name) if type(name) is str else None)
    call_id = control_contract.get('call_id') if isinstance(control_contract, dict) else None
    row = dict(rank=runtime.rank, members=list(runtime.group.members), sequence=generation,
        owner=owner, mode=runtime.mode, generation=generation, recipe_sha256=definition_sha,
        name=name, call_id=call_id, allowed=reason is None, reason=reason, boot_id=runtime.boot_id,
        binding_set_sha256=store.binding_set_sha256())
    replies = runtime.exchange(row)
    replies = runtime.group.checked_replies(replies, sequence=generation, owner=owner,
        binding=(runtime.mode, generation, definition_sha))
    if any(r.get('name') != name or r.get('call_id') != call_id or r.get('allowed') is not True for r in replies):
        failures = ';'.join(str(r['rank']) + ':' + str(r.get('reason') or 'METADATA_DIVERGED')
                            for r in replies if r.get('name') != name or r.get('call_id') != call_id or r.get('allowed') is not True)
        raise ValueError('V11_SHARED_CONTRACT_NOT_READY:' + failures)
    return replies


def catalogue(runtime):
    """Legacy per-recipe checks may restrict shared admission, never widen it."""
    from .module_contracts import check_bound
    try:
        check_bound(runtime)
    except Exception:
        pass  # check_bound revoked the affected records; catalogue reports why.
    from .quant_contracts import check_bound as quant_check_bound
    try:
        quant_check_bound(runtime)
    except Exception:
        pass
    from .parameter_contracts import check_bound as parameter_check_bound
    try:
        parameter_check_bound(runtime)
    except Exception:
        pass
    from .logits_contracts import check_bound as logits_check_bound
    try:
        logits_check_bound(runtime)
    except Exception:
        pass
    from .vision_contracts import check_bound as vision_check_bound
    try:
        vision_check_bound(runtime)
    except Exception:
        pass
    from .rope_contracts import check_bound as rope_check_bound
    try:
        rope_check_bound(runtime)
    except Exception:
        pass
    from .sampling_contracts import check_bound as sampling_check_bound
    try:
        sampling_check_bound(runtime)
    except Exception:
        pass
    from .collective_contracts import check_bound as collective_check_bound
    try:
        collective_check_bound(runtime)
    except Exception:
        pass
    from .native_collective_contracts import check_bound as native_collective_check_bound
    try:
        native_collective_check_bound(runtime)
    except Exception:
        pass
    from .native_row26_contracts import check_bound as native_row26_check_bound
    try:
        native_row26_check_bound(runtime)
    except Exception:
        pass
    from .native_input_contracts import check_bound as native_input_check_bound
    try:
        native_input_check_bound(runtime)
    except Exception:
        pass
    from .native_tail_binding import check_bound as native_tail_check_bound
    try:
        native_tail_check_bound(runtime)
    except Exception:
        pass
    from .kv_release_contracts import check_bound as release_check_bound
    try:
        release_check_bound(runtime)
    except Exception:
        pass
    from .kv_backend_binding import check_bound as kv_check_bound
    try:
        kv_check_bound(runtime)
    except Exception:
        pass
    from .kv_misdirect_binding import check_bound as misdirect_check_bound
    try:
        misdirect_check_bound(runtime)
    except Exception:
        pass
    from .pre_rope_binding import check_bound as pre_rope_check_bound
    try:
        pre_rope_check_bound(runtime)
    except Exception:
        pass
    if runtime.contract_store.foundation()['status'] == 'PASS':
        from .foundation_binding import current
        try:
            current(runtime)
        except Exception as error:
            for cid in ('C23','C36','C37','C38'):
                runtime.contract_store.observe_failure(cid,str(error) or type(error).__name__)
    report = runtime.contract_store.report(RECIPES)
    entries = {}
    for name, old in list(runtime.catalogue.items()):
        try:
            state = runtime.contract_store.recipe_state(name, RECIPES[name])
            value = dict(old, shared_contracts=state)
            provider_reason=old.get('provider_reason') or (old.get('reason') if not old.get('supported') else None)
            foundation=state.get('foundation') or runtime.contract_store.foundation()
            foundation_reason=None if foundation['status']=='PASS' else ('FOUNDATION_FAILED' if foundation['status']=='FAIL' else 'FOUNDATION_UNPROVEN')
            value.update(provider_reason=provider_reason,foundation_reason=foundation_reason)
            if not state['allowed']:
                value.update(supported=False, reason=provider_reason or state['reason'])
                value['environment'] = dict(old.get('environment', {}), state=state['state'],
                    allowed=False, reason=provider_reason or state['reason'],
                    provider_reason=provider_reason,foundation_reason=foundation_reason,qualification_granted=False)
            entries[name] = value
        except Exception as error:
            from .discovery import record,unavailable
            value=record(runtime,name,error,'bootstrap_catalogue_entry')
            value['environment']=unavailable(value['discovery_failure'],runtime.contract_store.foundation())
            entries[name]=value
    # Include failures discovered while formatting individual entries.
    report=runtime.contract_store.report(RECIPES)
    return entries, report
