"""Carry one injection event through private copies; copies are not readers."""


def origins(runtime):
    if not hasattr(runtime,'pending_origins'):runtime.pending_origins={}
    return runtime.pending_origins


def copy_edges(runtime,inputs,outputs):
    roots=origins(runtime)
    sources={roots.get(p,p) for p,_ in inputs}
    indices={index for _,index in inputs}
    if len(sources)!=1 or len(indices)!=1:
        runtime.failure=runtime.failure or 'B3_CONSUMER_COPY_ATTRIBUTION_AMBIGUOUS'
        return
    root=next(iter(sources));index=next(iter(indices))
    entries=([runtime.trace_pending[p] for p,_ in inputs if p in runtime.trace_pending]
             if getattr(runtime,'acceptance_trace',None) is not None else [])
    if entries and len({e[0] for e in entries})!=1:
        runtime.failure=runtime.failure or 'B3_TRACE_COPY_JOIN_AMBIGUOUS';return
    # Keep every live branch until a numeric reader, including the source used
    # by a later chunk/contiguous branch. pending owns each tensor's lifetime.
    for p,_ in inputs:roots[p]=root
    for output in outputs:
        p=output.untyped_storage().data_ptr()
        if p in runtime.pending and roots.get(p,p)!=root:
            runtime.failure=runtime.failure or 'B3_CONSUMER_COPY_DESTINATION_AMBIGUOUS';continue
        runtime.pending[p]=(index,output);roots[p]=root
        if entries:runtime.trace_pending[p]=entries[0]


def consumed(runtime,pointer,reader):
    if pointer not in runtime.pending:return False
    roots=origins(runtime);root=roots.get(pointer,pointer)
    index=runtime.pending[pointer][0]
    runtime.counts[index,1].add_(1)
    from .quant_component import consumed_index
    consumed_index(runtime,index,reader)
    if getattr(runtime,'acceptance_trace',None) is not None:runtime._trace_consumed(pointer,reader)
    for p in list(runtime.pending):
        if roots.get(p,p)==root:runtime.pending.pop(p);roots.pop(p,None)
    return True
