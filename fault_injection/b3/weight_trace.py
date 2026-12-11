"""Acceptance evidence for owned parameter regions; no qualification grants."""
from .acceptance_trace import tensor_record
from . import generic, primitives


def reference(runtime, site, original):
    value=original.detach().cpu()
    handler=runtime.recipe['handler']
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
    if trace is None:return
    bundle=runtime.recipe['handler']=='weight_scale'
    trace.count_basis='owned_parameter_bundle' if bundle else 'owned_parameter_region'
    primary_events={}
    for site,reason in runtime.vocabulary_guards.items():
        trace.begin(site=site,frame=0,request_ids=['@control/enable'],eligible=False,reason=reason)
    for index,target,replacement,_ in plan:
        site=runtime.targets[index]
        if bundle and target is runtime.weight_metadata[site]['derived']:
            if site not in primary_events:raise ValueError('B3_SCALE_COMPANION_ORDER')
            event=primary_events[site];row=trace.events[event]
            before,after,oracle=map(tensor_record,(target,replacement,reference(runtime,site,target)))
            row['companion']=dict(name='weight_scale_fp32',numeric_reader=False,original=before,replacement=after,reference=oracle,applied=False,restored=False)
            if signature(after)!=signature(oracle):
                trace.fail(event,'COMPANION_REFERENCE_MISMATCH');raise ValueError('B3_TRACE_COMPANION_REFERENCE_MISMATCH')
            runtime.weight_trace_regions.append((event,target))
            continue
        event=trace.begin(site=site,frame=0,request_ids=['@control/enable'],eligible=True)
        trace.prepare(event,target,replacement,reference(runtime,site,target))
        if bundle:
            if target is not runtime.weight_metadata[site]['scale'] or site in primary_events:raise ValueError('B3_SCALE_PRIMARY_IDENTITY')
            primary_events[site]=event
        runtime.weight_trace_regions.append((event,target))
        runtime.weight_trace_readers.setdefault(target.untyped_storage().data_ptr(),[]).append(event)


def signature(record):
    return record['shape'],record['dtype'],record['logical_sha256']


def applied(runtime,ordinal):
    trace=runtime.acceptance_trace;event,target=runtime.weight_trace_regions[ordinal]
    row=trace.events[event];site=row['site']
    if runtime.recipe['handler']=='weight_scale' and target is runtime.weight_metadata[site]['derived']:
        companion=row['companion'];actual=tensor_record(target)
        if not row['counts']['applied'] or companion['applied'] or signature(actual)!=signature(companion['replacement']):
            trace.fail(event,'COMPANION_APPLY_MISMATCH');raise ValueError('B3_TRACE_COMPANION_APPLY_MISMATCH')
        companion.update(applied=True,actual=actual)
    else:trace.applied(event)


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
    seen=set()
    for event,target in runtime.weight_trace_regions:
        if event in seen:continue
        seen.add(event)
        row=trace.events[event]
        if runtime.recipe['handler']=='weight_scale':
            companion=row.get('companion');derived=runtime.weight_metadata[row['site']]['derived']
            if companion is None:
                trace.fail(event,'COMPANION_PROOF_MISSING');continue
            after=tensor_record(derived);companion['recovery']=dict(boundary='STANDARD_SNAPSHOT_RESTORE_AFTER_DRAIN',**after)
            if signature(after)!=signature(companion['original']):
                trace.fail(event,'COMPANION_RESTORE_MISMATCH');runtime.failure=runtime.failure or 'B3_TRACE_COMPANION_RESTORE_MISMATCH';continue
            companion['restored']=True
            if not companion['applied']:
                trace.fail(event,'COMPANION_WRITE_NOT_COMPLETED');continue
        if not row['counts']['applied']:continue
        if not row['counts']['consumed']:
            trace.fail(event,'REAL_PARAMETER_CONSUMER_NOT_OBSERVED')
            # Preserve restoration facts without manufacturing a reader count.
            row['recovery_without_consumer']=tensor_record(target)
            continue
        try:trace.restored(event,target,boundary='STANDARD_SNAPSHOT_RESTORE_AFTER_DRAIN')
        except ValueError as error:
            trace.fail(event,str(error));runtime.failure=runtime.failure or str(error)
