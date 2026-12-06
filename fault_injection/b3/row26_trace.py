"""Acceptance-only evidence for the existing whole-region row26 operation."""
from .acceptance_trace import tensor_record


def prepare(runtime,site,proof,target,replacement):
    trace=runtime.acceptance_trace;event=None
    try:
        from .row26 import SOURCE_COLUMNS,maximum_rows
        event=trace.begin(site=site,frame=runtime.sequence,request_ids=runtime.request_ids,eligible=True)
        source=proof['tensor'];rows=proof['actual_tokens']
        if (proof['site']!=site or proof['sequence']!=runtime.sequence or
            proof['request_ids']!=runtime.request_ids or rows!=target.shape[0] or
            source.shape!=(rows,SOURCE_COLUMNS) or rows>maximum_rows()):
            raise ValueError('B3_ROW26_TRACE_PRODUCER_JOIN')
        # Reconstruct from original inputs, never from the proposed replacement.
        original=target.detach().cpu();producer=source.detach().cpu()
        oracle=original.clone();oracle[:,0:SOURCE_COLUMNS]=producer
        trace.prepare(event,target,replacement,oracle)
        trace.events[event].update(
            producer=dict(site=site,frame=proof['sequence'],request_ids=list(proof['request_ids']),
                          actual_tokens=rows,tensor=tensor_record(producer)),
            written_columns=[0,SOURCE_COLUMNS],preserved_columns=[SOURCE_COLUMNS,target.shape[1]],
            preserved_tail=tensor_record(original[:,SOURCE_COLUMNS:]),
            native_library_sha256=(getattr(runtime,'native_config',None) or {}).get('sha256'),
            region_layout='one_contiguous_residual_prefix',physical_rows=rows)
        return event,True
    except Exception as error:
        if event is not None:trace.fail(event,str(error))
        runtime.failure=runtime.failure or str(error);runtime.counts[runtime.indices[site],2].add_(1)
        return event,False
