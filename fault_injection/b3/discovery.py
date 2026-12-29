"""Fail-closed descriptions for read-only, per-recipe discovery only.

Never used to suppress injection, restoration, audit or shared setup failures.
"""
import copy
import traceback


def describe_error(error, phase):
    return dict(phase=phase, exception_type=type(error).__module__+'.'+type(error).__qualname__,
                message=str(error), traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)))


def unavailable(failure, foundation=None):
    fnd=foundation or dict(status='UNKNOWN',blocking_contracts=[],reasons=['FOUNDATION_UNPROVEN'])
    foundation_reason=None if fnd['status']=='PASS' else ('FOUNDATION_FAILED' if fnd['status']=='FAIL' else 'FOUNDATION_UNPROVEN')
    return dict(state='unavailable',allowed=False,reason=failure['message'] or failure['exception_type'],
                provider_reason=failure['message'] or failure['exception_type'],foundation_reason=foundation_reason,
                discovery_failure=copy.deepcopy(failure),foundation=fnd,
                blocking_contracts=list(fnd.get('blocking_contracts',[])),
                unresolved_branches=[],unresolved_roles=[],qualification_granted=False)


def record(runtime, name, error, phase):
    if not hasattr(runtime,'discovery_failures'):runtime.discovery_failures={}
    store=runtime.contract_store
    previous=store.discovery_failures.get(name) if store is not None else None
    failure=runtime.discovery_failures.setdefault(name,previous or describe_error(error,phase))
    runtime.target_cache.pop(name,None)
    if store is not None:store.record_discovery_failure(name,failure)
    entry=dict(name=name,supported=False,reason=failure['message'] or failure['exception_type'],
               provider_reason=failure['message'] or failure['exception_type'],
               discovery_failure=copy.deepcopy(failure),environment=unavailable(failure))
    runtime.catalogue[name]=entry
    return entry
