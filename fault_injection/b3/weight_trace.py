"""Acceptance evidence for owned parameter regions; no qualification grants."""
from .acceptance_trace import tensor_record
from . import generic, primitives


def reference(runtime, site, original):
    handler=runtime.recipe['handler']
    if handler=='generic' and generic.RECIPES[runtime.recipe['name']].mode=='precision':
        from .acceptance_reference import precision_reference
        # The reference operates on logical values. Direct int8 NZ -> float
        # conversion on this stack changes the lane layout. Normalize only
        # this private reference input; the parameter and daily path stay intact.
        source=original
        if original.device.type=='npu':
            import torch_npu
            source=torch_npu.npu_format_cast(original,2)
        return precision_reference(source,evidence=True)
    value=original.detach().cpu()
    if handler=='generic':
        return generic.transform(value,generic.RECIPES[runtime.recipe['name']],site=site)
    if handler=='weight_sign':return primitives.bit_flip_sign(value)
    if handler=='weight_requant':return primitives.weight_requant(value)
    if handler=='vocabulary_zero':return __import__('torch').zeros_like(value)
    if handler=='weight_scale':
        # Read the actual immutable scale, independently of the device maximum.
        maximum=runtime.weight_metadata[site]['scale'].detach().cpu().float().abs().amax()
        # Both copies derive from the BF16 primary representation.
        result=(maximum*64).to(runtime.weight_metadata[site]['scale'].dtype).to(value.dtype)
        return result.expand_as(value).clone()
    raise ValueError('B3_WEIGHT_REFERENCE_UNSUPPORTED')


def prepare(runtime, plan):
    """All references are checked before the first parameter write."""
    trace=runtime.acceptance_trace
    runtime.weight_trace_regions=[];runtime.weight_trace_readers={}
    runtime.weight_trace_writes=[];runtime.weight_trace_auxiliaries=[]
    if trace is None:return
    trace.count_basis='owned_parameter_region'
    for site,reason in runtime.vocabulary_guards.items():
        trace.begin(site=site,frame=0,request_ids=['@control/enable'],eligible=False,reason=reason)
    primary={}
    for index,target,replacement,_ in plan:
        site=runtime.targets[index]
        if runtime.recipe['handler']=='weight_scale':
            meta=runtime.weight_metadata[site]
            if target is meta['derived']:
                if site not in primary:raise ValueError('B3_SCALE_PRIMARY_BEFORE_MIRROR')
                event=primary[site]
                from .weight_scale_trace import prepare_auxiliary
                auxiliary=prepare_auxiliary(target,replacement,reference(runtime,site,target))
                trace.events[event]['auxiliary_regions']=[auxiliary]
                runtime.weight_trace_writes.append((event,target,auxiliary))
                runtime.weight_trace_auxiliaries.append((event,target,auxiliary))
                continue
            if target is not meta['scale'] or site in primary:
                raise ValueError('B3_SCALE_PRIMARY_IDENTITY')
        event=trace.begin(site=site,frame=0,request_ids=['@control/enable'],eligible=True)
        trace.prepare(event,target,replacement,reference(runtime,site,target))
        if runtime.recipe['handler']=='weight_scale':
            primary[site]=event
            trace.count_basis='owned_primary_scale_with_auxiliary_mirror'
            trace.events[event]['parameter_role']='weight_scale'
        runtime.weight_trace_regions.append((event,target))
        runtime.weight_trace_writes.append((event,target,None))
        runtime.weight_trace_readers.setdefault(target.untyped_storage().data_ptr(),[]).append(event)
    if primary and len(runtime.weight_trace_auxiliaries)!=len(primary):
        raise ValueError('B3_SCALE_MIRROR_REQUIRED')


def applied(runtime,ordinal):
    trace=runtime.acceptance_trace
    event,target,auxiliary=runtime.weight_trace_writes[ordinal]
    if auxiliary is None:
        trace.applied(event)
    else:
        from .weight_scale_trace import applied_auxiliary
        try:applied_auxiliary(auxiliary,target)
        except ValueError as error:
            trace.fail(event,str(error));raise


def consumed(runtime,pointer,reader):
    trace=runtime.acceptance_trace
    if trace is None:return
    if not runtime.request_ids:raise ValueError('B3_WEIGHT_READER_REQUEST_ID_MISSING')
    for event in runtime.weight_trace_readers.get(pointer,[]):
        trace.consumed(event,reader)
        row=trace.events[event]
        row.setdefault('request_reads',[])
        if len(row['request_reads'])>=trace.capacity:
            trace.exhausted=True
            trace.fail(event,'B3_WEIGHT_READER_EVIDENCE_CAPACITY')
            continue
        row['request_reads'].append(dict(frame=runtime.sequence,request_ids=list(runtime.request_ids),reader=reader))


def restored(runtime):
    """Called only after standard snapshot restoration has succeeded."""
    trace=runtime.acceptance_trace
    if trace is None:return
    for event,target,auxiliary in runtime.weight_trace_auxiliaries:
        from .weight_scale_trace import restored_auxiliary
        try:restored_auxiliary(auxiliary,target)
        except ValueError as error:
            trace.fail(event,str(error));runtime.failure=runtime.failure or str(error)
    for event,target in runtime.weight_trace_regions:
        row=trace.events[event]
        if not row['counts']['applied']:continue
        if not row['counts']['consumed']:
            trace.fail(event,'REAL_PARAMETER_CONSUMER_NOT_OBSERVED')
            # Preserve restoration facts without manufacturing a reader count.
            row['recovery_without_consumer']=tensor_record(target)
            continue
        try:trace.restored(event,target,boundary='STANDARD_SNAPSHOT_RESTORE_AFTER_DRAIN')
        except ValueError as error:
            trace.fail(event,str(error));runtime.failure=runtime.failure or str(error)
