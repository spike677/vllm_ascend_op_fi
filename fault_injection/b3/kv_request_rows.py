"""Join prepared token rows to allocator-owned slots, before any KV write.

This is a metadata planner, not an admission grant or a cache mutation. It
accepts actual row order, never scheduler dictionary order or padded rows.
"""
import re
import torch
from .kv_slot_access import validate


def require(value, reason):
    if not value:raise ValueError(reason)


def plan(rows, notices, site, cache, slots):
    validate(cache)
    require(rows.get('status')=='OBSERVED' and rows.get('token_row_status')=='OBSERVED',
            'B3_KV_REQUEST_ROWS_UNPROVEN')
    ids=rows.get('request_ids');ranges=rows.get('token_row_ranges');inverse=rows.get('request_to_row')
    require(type(ids) is list and ids and all(type(r) is str and r for r in ids)
            and len(set(ids))==len(ids) and inverse=={r:i for i,r in enumerate(ids)}
            and type(ranges) is dict and set(ranges)==set(ids), 'B3_KV_REQUEST_ROW_INVERSE')
    require(isinstance(slots,torch.Tensor) and slots.ndim==1
            and slots.dtype in (torch.int32,torch.int64) and slots.device==cache.device,
            'B3_KV_REQUEST_SLOT_TENSOR')
    cursor=0;used=set();result=[]
    for rid in ids:
        span=ranges[rid]
        require(type(span) in (list,tuple) and len(span)==2 and all(type(n) is int for n in span)
                and span[0]==cursor and span[1]>span[0], 'B3_KV_REQUEST_ROW_PARTITION')
        begin,end=span;cursor=end;notice=notices.get(rid)
        require(type(notice) is dict and notice.get('request_id')==rid
                and type(notice.get('request_generation')) is str
                and re.fullmatch(r'[0-9a-f]{32}',notice['request_generation']) is not None
                and type(notice.get('token_count')) is int and notice['token_count']==end-begin
                and site in notice.get('full_attention_layers',[]), 'B3_KV_REQUEST_TICKET_MISMATCH')
        allocation=notice.get('allocation_block_size');start=notice.get('token_start');group=notice.get('group_id')
        require(type(allocation) is int and allocation>0 and allocation%cache.shape[1]==0
                and type(start) is int and start>=0 and type(group) is int and group>=0,
                'B3_KV_REQUEST_ALLOCATION')
        pages=notice.get('pages')
        require(type(pages) is list and all(type(p) in (list,tuple) and len(p)==2
                and all(type(v) is int and v>=0 for v in p) for p in pages), 'B3_KV_REQUEST_PAGES')
        owned=[p for g,p in pages if g==group]
        require(owned and len(set(owned))==len(owned) and (start+end-begin-1)//allocation<len(owned),
                'B3_KV_REQUEST_PAGE_RANGE')
        expected=[owned[t//allocation]*allocation+t%allocation for t in range(start,start+end-begin)]
        require(max(expected)<cache.shape[0]*cache.shape[1], 'B3_KV_REQUEST_SLOT_BOUNDS')
        require(not used.intersection(expected), 'B3_KV_REQUEST_SHARED_WRITE_SLOT')
        used.update(expected)
        require(end<=slots.numel(), 'B3_KV_REQUEST_SLOT_COUNT')
        actual=slots[begin:end]
        valid=(actual==torch.tensor(expected,dtype=slots.dtype,device=slots.device)).all()
        result.append(dict(request_id=rid,row_start=begin,row_end=end,notice=notice,
                           slots=expected,mapping_valid=valid))
    require(cursor==slots.numel(), 'B3_KV_REQUEST_PADDING_OR_MISSING_ROWS')
    return result
