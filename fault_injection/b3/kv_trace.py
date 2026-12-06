"""Acceptance-only new-slot writer, real reader and before-free evidence."""
import torch
from .acceptance_trace import tensor_record


def prepare(runtime,site,cache,slots,notice,producer,replacement,reference):
    trace=runtime.acceptance_trace
    if trace is None:return None
    trace.count_basis='owned_new_slot_write'
    index=torch.tensor(slots,dtype=torch.int64,device=cache.device)
    original=cache.view(-1,*cache.shape[-2:]).index_select(0,index)
    count=len(slots)
    changed=replacement[:count].reshape_as(original)
    from .acceptance_semantics import ReferenceValue
    oracle=reference.reshape_slice(count,original) if isinstance(reference,ReferenceValue) else reference[:count].reshape_as(original)
    event=trace.begin(site=site,frame=runtime.sequence,request_ids=[notice['request_id']],eligible=True)
    try:trace.prepare(event,original,changed,oracle)
    except ValueError:
        from .acceptance_diagnostic import slot
        slot(runtime,event,oracle.value if isinstance(oracle,ReferenceValue) else oracle,changed,stage='REFERENCE')
        trace.events[event]['diagnostic_stage']='BEFORE_WRITE_REFERENCE'
        raise
    trace.events[event].update(producer=tensor_record(producer[:count].reshape_as(original)),
        slot_ids=list(slots),request_generation=notice['request_generation'],
        pages=notice['pages'],allocation_block_size=notice['allocation_block_size'])
    runtime.kv_trace_events.setdefault((site,notice['request_id']),[]).append((event,cache,index))
    if not getattr(trace,'slot_diagnostic_taken',False):
        if not hasattr(trace,'kv_diagnostic_expected'):trace.kv_diagnostic_expected={}
        trace.kv_diagnostic_expected[event]=changed.detach().cpu().clone()
    return event


def written(runtime,event,cache,slots):
    if event is None:return
    trace=runtime.acceptance_trace
    index=torch.tensor(slots,dtype=torch.int64,device=cache.device)
    actual=tensor_record(cache.view(-1,*cache.shape[-2:]).index_select(0,index))
    row=trace.events[event];row['actual_write']=actual
    # A real write has occurred, even if the writer produced unexpected bytes.
    trace.applied(event)
    expected=row['reference']
    saved=getattr(trace,'kv_diagnostic_expected',{}).pop(event,None)
    if (actual['shape'],actual['dtype'],actual['logical_sha256'])!=(expected['shape'],expected['dtype'],expected['logical_sha256']):
        trace.fail(event,'B3_KV_ACTUAL_WRITE_REFERENCE_MISMATCH')
        runtime.failure=runtime.failure or 'B3_KV_ACTUAL_WRITE_REFERENCE_MISMATCH'
        if saved is not None:
            from .acceptance_diagnostic import slot
            slot(runtime,event,saved,cache.view(-1,*cache.shape[-2:]).index_select(0,index))
            row['diagnostic_stage']='AFTER_REAL_WRITER'


def consumed(runtime,site,rid,reader):
    if runtime.acceptance_trace is None:return
    from . import misdirect_trace
    misdirect_trace.consumed(runtime,site,rid,reader)
    for event,_,_ in runtime.kv_trace_events.get((site,rid),[]):
        if runtime.acceptance_trace.events[event]['counts']['applied']:
            runtime.acceptance_trace.consumed(event,reader)


def restored(runtime,rid):
    """The original SlotLedger has already restored and verified every lease."""
    if runtime.acceptance_trace is None:return
    from . import misdirect_trace
    misdirect_trace.restored(runtime,rid)
    for key in [key for key in runtime.kv_trace_events if key[1]==rid]:
        for event,cache,index in runtime.kv_trace_events[key]:
            if not runtime.acceptance_trace.events[event]['counts']['applied']:continue
            value=cache.view(-1,*cache.shape[-2:]).index_select(0,index)
            try:runtime.acceptance_trace.restored(event,value,boundary='ACTUAL_ENGINE_BEFORE_FREE')
            except ValueError as error:
                runtime.acceptance_trace.fail(event,str(error))
                runtime.failure=runtime.failure or str(error)
        del runtime.kv_trace_events[key]
