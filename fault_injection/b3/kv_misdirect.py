"""Request-owned K/V wrong destination; retain old source, honor later writers."""
import torch


def select_destination(notice,source,held,block_size,relation):
    allocation=notice['allocation_block_size']
    pages=[page for group,page in notice['pages'] if group==notice['group_id']]
    last=notice['token_start']+notice['token_count']-1
    for position in range(last):
        slot=pages[position//allocation]*allocation+position%allocation
        match=(slot//block_size==source//block_size) if relation=='in_block' else (slot//block_size!=source//block_size)
        if match and slot not in held and slot!=source:return slot
    return None


def call(runtime,site,impl,notice,expected,mapping_valid,binding,original):
    r=runtime;index=r.indices[site];key,value=impl.key_cache,impl.value_cache
    from . import misdirect_trace
    if key is None or value is None or key.shape!=value.shape or not key.is_contiguous() or not value.is_contiguous():
        raise ValueError('B3_MISDIRECT_KV_LAYOUT')
    ledger=r.kv_ledger;rid=notice['request_id']
    for suffix in ('','/value'):
        ledger.supersede_by_legal_writer(site+suffix,notice,expected)
    held=set()
    for suffix in ('','/value'):
        held.update(ledger.entries.get((site+suffix,rid),{}).get('slots',()))
    source=expected[-1]
    destination=select_destination(notice,source,held,key.shape[1],r.recipe['block_relation'])
    if destination is None:
        r.skipped_no_destination=getattr(r,'skipped_no_destination',0)+1
        result=original(*binding.args,**binding.kwargs)
        misdirect_trace.legal_writer(r,site,notice,expected,binding.arguments['key'],binding.arguments['value'],mapping_valid)
        misdirect_trace.skipped(r,site,notice)
        return result
    pair=[source,destination]
    size=4*key.shape[-2]*key.shape[-1]*key.element_size()
    if ledger.bytes+size>ledger.budget:raise ValueError('B3_KV_NEW_SLOT_BUDGET')
    kflat,vflat=key.view(-1,*key.shape[-2:]),value.view(-1,*value.shape[-2:])
    old_k,old_v=kflat[source].clone(),vflat[source].clone()
    output=original(*binding.args,**binding.kwargs)
    misdirect_trace.legal_writer(r,site,notice,expected,binding.arguments['key'],binding.arguments['value'],mapping_valid)
    intended_k,intended_v=kflat[source].clone(),vflat[source].clone()
    count=notice['token_count']
    actual_k=binding.arguments['key'][:count].reshape(count,*key.shape[-2:])[-1]
    actual_v=binding.arguments['value'][:count].reshape(count,*value.shape[-2:])[-1]
    valid=(mapping_valid & (intended_k.view(torch.int16)==actual_k.view(torch.int16)).all() &
           (intended_v.view(torch.int16)==actual_v.view(torch.int16)).all())
    events,allowed=misdirect_trace.prepare(r,site,notice,pair,[(site,key,old_k,intended_k),
        (site+'/value',value,old_v,intended_v)])
    if not allowed:return output
    # Back up the real producer's completed source/destination values, not
    # obsolete bytes from before its legitimate cache write.
    ledger.capture(site,key,pair,notice,valid)
    ledger.capture(site+'/value',value,pair,notice,valid)
    measured = getattr(r, 'effect_changes', None) is not None
    if measured:
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            correct_pairs = [flat[pair].clone() for flat in (kflat, vflat)]
    for flat,old,intended in ((kflat,old_k,intended_k),(vflat,old_v,intended_v)):
        flat[source].copy_(torch.where(valid,old,flat[source]))
        flat[destination].copy_(torch.where(valid,intended,flat[destination]))
    if measured:
        from .effect_changes import observe
        with _disable_current_modes():
            for component, flat, correct in zip(('key_wrong_destination', 'value_wrong_destination'), (kflat, vflat), correct_pairs):
                observe(r, site, correct, flat[pair], component)
    misdirect_trace.written(r,notice,events)
    r.counts[index,0].add_(valid.to(torch.int64));r.counts[index,2].add_((~valid).to(torch.int64))
    r.call_ordinals[index]+=1
    return output
