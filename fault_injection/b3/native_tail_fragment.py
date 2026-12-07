"""C31 new decode V region and exact tail-zero reference, no model writes."""
import torch
from .foundation_binding import require
from .native_region_probe import digest
from .environment import fingerprint


def region(cache,slot,mapping):
    require(isinstance(cache,torch.Tensor) and cache.dtype==torch.bfloat16 and cache.ndim==4
        and cache.is_contiguous() and cache.shape[-1]>=32,'NATIVE41_CACHE_LAYOUT')
    require(type(slot) is int and mapping['token_count']==1 and mapping['token_start']>0
        and mapping['slots']==[slot] and 0<=slot<cache.shape[0]*cache.shape[1],'NATIVE41_NEW_DECODE_SLOT')
    value=cache.view(-1,cache.shape[-2]*cache.shape[-1])[slot]
    require(value.numel()*value.element_size()<=1<<20,'NATIVE41_SINGLE_REGION_BUDGET')
    indices=[h*cache.shape[-1]+i for h in range(cache.shape[-2]) for i in range(cache.shape[-1]-32,cache.shape[-1])]
    expected=value.detach().cpu().clone();expected[indices]=0
    return value,dict(slot=slot,heads=cache.shape[-2],head_size=cache.shape[-1],indices=indices,
        original_sha256=digest(value),expected_sha256=digest(expected),bytes=value.numel()*value.element_size())


def review_lease(events,proof,target,reader_sequence):
    require([e['method'] for e in events]==['acquire','apply','consumed','restore'],'NATIVE41_LEASE_ORDER')
    for e in events:
        require(e['proof_sha256']==fingerprint({k:v for k,v in e.items() if k not in ('kind','sequence','proof_sha256')}),
            'NATIVE41_LEASE_SHA')
    a,w,c,r=events;require(a['token']==w['token']==c['token']==r['token'],'NATIVE41_ONE_LEASE')
    require(a['sequence']<w['sequence']<reader_sequence<c['sequence']<r['sequence'],'NATIVE41_ACTUAL_READ_ORDER')
    require(a['tensor']==[target] and a['before']==a['after']['sha256']==proof['original_sha256'],'NATIVE41_ACTUAL_REGION')
    require(w['mode']==5 and w['indices']==proof['indices'] and w['after']['sha256']==proof['expected_sha256']
        and w['after']['applied'] and not w['after']['consumed'],'NATIVE41_TAIL_REFERENCE')
    require(c['before']['sha256']==c['after']['sha256']==proof['expected_sha256'] and c['after']['consumed'],
        'NATIVE41_CONSUMED_BYTES')
    require(r['after']['sha256']==proof['original_sha256'],'NATIVE41_RESTORE_NEW_V')
    return dict(bytes=proof['bytes'],changed_elements=len(proof['indices']),leases=1)
