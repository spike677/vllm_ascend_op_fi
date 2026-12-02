"""Test-only proof failure after a real persistent-region consumer completed.

This module is not a product fault variant. Only the dedicated suite's exact
test authority may arm it; it changes no tensor, count, or recovery evidence.
"""
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for

ATTRIBUTE = '_dcat_suite_forced_model_failure'
MECHANISMS = ('external.row2_faulty_requant', 'external.row14_int8_token_post')


def control(worker, action, options):
    authority = authority_for(worker)
    if (authority is None or authority is not getattr(worker, '_dcat_suite_test_authority', None)
            or authority.source != 'BLUE_COMBINATION'
            or authority.authorize_operator('product-acceptance', 'forced_model_failure') is not True):
        raise PermissionError('FORCED_FAILURE_DEDICATED_TEST_AUTHORITY_REQUIRED')
    if action == 'arm':
        if set(options) != {'mechanism', 'ranks'} or options['mechanism'] not in MECHANISMS:
            raise ValueError('FORCED_FAILURE_EXPLICIT_PERSISTENT_CASE_REQUIRED')
        ranks = options['ranks']
        if ranks not in ([0], [1], [0, 1]):
            raise ValueError('FORCED_FAILURE_TP2_RANK_SELECTION_REQUIRED')
        if hasattr(worker, ATTRIBUTE):
            raise ValueError('FORCED_FAILURE_ALREADY_ARMED')
        lease = worker._demoncat_worker_fault_runtime._leases.get(options['mechanism'])
        if lease is None or lease.phase != 'ATTEMPTED':
            raise ValueError('FORCED_FAILURE_ENABLED_LEASE_REQUIRED')
        provider = lease.provider
        state = getattr(provider, '_model_failure_state', None)
        if state is None or (state.owner, state.generation) != (lease.native_owner, lease.generation):
            raise ValueError('FORCED_FAILURE_LEDGER_IDENTITY_REQUIRED')
        region = provider.regions
        if 'consumed' in vars(region):
            raise ValueError('FORCED_FAILURE_CONSUMER_ALREADY_WRAPPED')
        evidence = dict(rank=state.rank, owner=state.owner, generation=state.generation,
                        mechanism=options['mechanism'], selected=state.rank in ranks,
                        fired=False, real_consumer_completed=False)
        original = region.consumed
        def after_consumer(*args, **kwargs):
            result = original(*args, **kwargs)
            if evidence['selected'] and not evidence['fired']:
                evidence.update(fired=True, real_consumer_completed=True)
                raise RuntimeError('FORCED_PROOF_INCOMPLETE_TEST_ONLY')
            return result
        region.consumed = after_consumer
        setattr(worker, ATTRIBUTE, (region, after_consumer, evidence, state))
    elif action not in ('query', 'remove') or options:
        raise ValueError('FORCED_FAILURE_CONTROL_INVALID')
    held = getattr(worker, ATTRIBUTE, None)
    if held is None:
        return dict(status='NOT_ARMED', rank=worker.rank)
    region, wrapper, evidence, state = held
    result = dict(status='ARMED', **evidence, model_failure=state.snapshot())
    if action == 'remove':
        if vars(region).get('consumed') is not wrapper:
            raise ValueError('FORCED_FAILURE_WRAPPER_OWNER_CHANGED')
        delattr(region, 'consumed')
        delattr(worker, ATTRIBUTE)
        result['status'] = 'REMOVED'
    return result
