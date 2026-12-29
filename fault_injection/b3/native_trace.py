"""Acceptance records around the existing Native write/read/restore protocol."""
from .acceptance_trace import tensor_record


def prepare(runtime,site,target,expected):
    trace=runtime.acceptance_trace
    event=None
    try:
        event=trace.begin(site=site,frame=runtime.sequence,request_ids=runtime.request_ids,eligible=True)
        trace.prepare(event,target,expected,expected.detach().cpu())
        trace.events[event]['native_library_sha256']=(getattr(runtime,'native_config',None) or {}).get('sha256')
        return event,True
    except Exception as error:
        if event is not None:trace.fail(event,str(error))
        runtime.failure=runtime.failure or str(error);runtime.counts[runtime.indices[site],2].add_(1)
        return event,False


def applied(runtime,event,target):
    trace=runtime.acceptance_trace;trace.applied(event)
    actual=tensor_record(target);row=trace.events[event];row['actual_write']=actual
    expected=row['reference']
    if any(actual[k]!=expected[k] for k in ('shape','dtype','logical_sha256')):
        trace.fail(event,'B3_NATIVE_WRITE_REFERENCE_MISMATCH')
        runtime.failure=runtime.failure or 'B3_NATIVE_WRITE_REFERENCE_MISMATCH'
        runtime.counts[runtime.indices[row['site']],2].add_(1)


def finish(runtime,event,target,reader):
    trace=runtime.acceptance_trace
    trace.consumed(event,reader)
    try:trace.restored(event,target,boundary='STANDARD_NATIVE_CONSUMED_RESTORE_RELEASE')
    except ValueError as error:
        trace.fail(event,str(error));runtime.failure=runtime.failure or str(error)
        runtime.counts[runtime.indices[trace.events[event]['site']],2].add_(1)
