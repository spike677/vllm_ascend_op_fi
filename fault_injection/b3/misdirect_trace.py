"""Per-slot proof of wrong destinations and subsequent legal writers."""
import torch
from .acceptance_trace import tensor_record


def enabled(r):return getattr(r,'acceptance_trace',None) is not None


def fail(r,event,site,reason):
    r.acceptance_trace.fail(event,reason)
    r.failure=r.failure or reason;r.counts[r.indices[site.removesuffix('/value')],2].add_(1)


def legal_writer(r,site,notice,slots,key,value,mapping_valid):
    """Called after the existing writer returned, never writes a cache byte."""
    if not enabled(r):return
    table=getattr(r,'misdirect_trace_events',{})
    for name,producer in ((site,key),(site+'/value',value)):
        rows=table.get((name,notice['request_id']),[]);remaining=[]
        for row in rows:
            if row['slot'] not in slots:remaining.append(row);continue
            event=row['event'];record=r.acceptance_trace.events[event];c=record['counts']
            try:
                if (not bool(mapping_valid.item()) or c['consumed']!=1 or c['restored'] or
                        record['request_generation']!=notice['request_generation']):
                    raise ValueError('B3_LEGAL_WRITER_PRIOR_READ_OR_GENERATION_UNPROVEN')
                actual=tensor_record(row['cache'].view(-1,*row['cache'].shape[-2:])[row['slot']])
                expected=tensor_record(producer[:len(slots)].reshape(len(slots),*row['cache'].shape[-2:])[slots.index(row['slot'])])
                if any(actual[k]!=expected[k] for k in ('shape','dtype','logical_sha256')):
                    raise ValueError('B3_LEGAL_WRITER_REPLACEMENT_MISMATCH')
                record['recovery']=dict(boundary='ACTUAL_LEGAL_WRITER_REPLACES_OLD_LEASE',
                    old_snapshot_written_back=False,request_generation=notice['request_generation'],
                    actual=actual,expected=expected)
                c['restored']=1
            except ValueError as error:fail(r,event,name,str(error))
        if remaining:table[(name,notice['request_id'])]=remaining
        else:table.pop((name,notice['request_id']),None)


def prepare(r,site,notice,pair,regions,*,valid):
    if not enabled(r):return [],True
    trace=r.acceptance_trace;trace.count_basis='owned_slot_write'
    events=[]
    try:
        if valid.numel()!=1 or not bool(valid.item()):raise ValueError('B3_MISDIRECT_ACCEPTANCE_INVALID_MAPPING_OR_SOURCE')
        for name,cache,old,intended in regions:
            flat=cache.view(-1,*cache.shape[-2:])
            for role,slot,replacement in (('retained_old_source',pair[0],old),('wrong_destination',pair[1],intended)):
                event=trace.begin(site=name,frame=r.sequence,request_ids=[notice['request_id']],eligible=True)
                from .acceptance_copy_reference import mapped_reference
                # Both inputs are pre-write source values. The real path's
                # where stage is part of the copy contract, including NaN bits.
                oracle=mapped_reference(replacement,flat[slot],valid)
                planned=torch.where(valid,replacement,flat[slot])
                events.append(dict(event=event,site=name,slot=slot,cache=cache,
                                   diagnostic_expected=oracle.detach().contiguous().view(torch.uint8).cpu().view(oracle.dtype)))
                trace.prepare(event,flat[slot],planned,oracle)
                trace.events[event].update(slot=slot,role=role,source_slot=pair[0],destination_slot=pair[1],
                    block_relation=r.recipe['block_relation'],request_generation=notice['request_generation'],
                    pages=notice['pages'],allocation_block_size=notice['allocation_block_size'])
        return events,True
    except Exception as error:
        for row in events:trace.fail(row['event'],str(error))
        r.failure=r.failure or str(error);r.counts[r.indices[site],2].add_(1)
        return [],False


def skipped(r,site,notice):
    if not enabled(r):return
    try:
        for name in (site,site+'/value'):
            r.acceptance_trace.begin(site=name,frame=r.sequence,request_ids=[notice['request_id']],
                eligible=False,reason='NO_OWNED_DESTINATION_WITH_REQUIRED_BLOCK_RELATION')
    except ValueError as error:
        r.failure=r.failure or str(error);r.counts[r.indices[site],2].add_(1)


def written(r,notice,events):
    if not enabled(r):return
    if not hasattr(r,'misdirect_trace_events'):r.misdirect_trace_events={}
    for row in events:
        trace=r.acceptance_trace;event=row['event'];trace.applied(event)
        actual=tensor_record(row['cache'].view(-1,*row['cache'].shape[-2:])[row['slot']])
        record=trace.events[event];record['actual_write']=actual
        expected=row.pop('diagnostic_expected')
        if any(actual[k]!=record['reference'][k] for k in ('shape','dtype','logical_sha256')):
            fail(r,event,row['site'],'B3_MISDIRECT_ACTUAL_WRITE_MISMATCH')
            from .acceptance_diagnostic import slot
            slot(r,event,expected,row['cache'].view(-1,*row['cache'].shape[-2:])[row['slot']])
        r.misdirect_trace_events.setdefault((row['site'],notice['request_id']),[]).append(row)


def consumed(r,site,rid,reader):
    for row in getattr(r,'misdirect_trace_events',{}).get((site,rid),[]):
        r.acceptance_trace.consumed(row['event'],reader)


def restored(r,rid):
    table=getattr(r,'misdirect_trace_events',{})
    for key in [key for key in table if key[1]==rid]:
        for row in table[key]:
            actual=row['cache'].view(-1,*row['cache'].shape[-2:])[row['slot']]
            try:r.acceptance_trace.restored(row['event'],actual,boundary='STANDARD_SLOT_LEDGER_BEFORE_FREE')
            except ValueError as error:fail(r,row['event'],row['site'],str(error))
        del table[key]
