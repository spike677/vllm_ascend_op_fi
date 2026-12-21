"""Prove main (uncompressed) QSA addresses and the actual GBSA input range."""
from dataclasses import dataclass

import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import require
from .service_alias import Owner

PAGE = 128
GROUP = 4


def integers(t):
    require(isinstance(t,torch.Tensor) and t.dtype in (torch.int32,torch.int64),'QSA_PAGE_TYPE')
    return t.detach().cpu().tolist()


def geometry(caches):
    key,value=caches
    require(key.ndim==4 and key.shape==value.shape and key.shape[1]==PAGE and
            key.shape[0]>1 and key.shape[2]>0 and key.shape[3]>0 and
            key.dtype==value.dtype==torch.bfloat16 and key.device==value.device,
            'QSA_MAIN_LAYOUT')
    heads,width=key.shape[-2:]
    for cache in caches:
        require(not cache.requires_grad and cache.stride(-1)==1 and
                (heads==1 or cache.stride(2)==width) and cache.stride(1)>=heads*width and
                cache.stride(0)>=PAGE*cache.stride(1),'QSA_MAIN_STRIDE')
    # Physical pool pages may be packed with unrelated owners. Check the byte
    # intervals of the actual K and V descriptors, without reading the pool.
    if key.untyped_storage().data_ptr()==value.untyped_storage().data_ptr():
        require(key.stride(0)==value.stride(0),'QSA_MAIN_POOL')
        pitch=key.stride(0)
        delta=(value.storage_offset()-key.storage_offset())%pitch
        def extent(t):
            return (PAGE-1)*t.stride(1)+heads*width
        require(extent(key)<=delta and delta+extent(value)<=pitch,'QSA_MAIN_OVERLAP')
    return dict(shape=list(key.shape),key=list(key.stride()),value=list(value.stride()),
                dtype=str(key.dtype))


def distinct_pools(pools):
    """Bound actual strided page spans, without reading KV values or walking all pages."""
    lanes=[]
    for pair in pools:
        geometry(pair)
        for t in pair:
            unit=t.element_size()
            start=t.data_ptr()
            pitch=t.stride(0)*unit
            size=((PAGE-1)*t.stride(1)+t.shape[2]*t.shape[3])*unit
            stop=start+(t.shape[0]-1)*pitch+size
            require(start and stop<=t.untyped_storage().data_ptr()+t.untyped_storage().nbytes(),
                    'CACHE_OUTSIDE_POOL')
            for device,left,right,step,length in lanes:
                require(t.device==device,'CACHE_POOL_DEVICE')
                if stop<=left or start>=right:
                    continue
                # Disjoint lanes in a common packed block are legal. Unproven
                # intersections of unlike pitches cannot authorize writers.
                offset=(start-left)%pitch
                require(step==pitch and length<=offset and offset+size<=pitch,'CACHE_LAYER_OVERLAP')
            lanes.append((t.device,start,stop,pitch,size))


@dataclass(frozen=True)
class Row:
    query: int
    request: int
    owner: Owner
    prefill: bool

    def slot(self):
        return self.owner.cache_slot

    def page(self):
        return self.slot()//PAGE


def main_rows(main,side,spans,state_slots,caches):
    """Only current request suffixes may be written. Prefix-only pages may be shared."""
    geometry(caches)
    n=main.num_actual_tokens
    require(type(n) is int and n>0 and side.num_actual_tokens==n and
            getattr(side,'pcp_context',None) is None and not getattr(main,'pcp_full_graph',False),
            'QSA_MAIN_MAPPING')
    validate_spans(spans,n)
    require([x.start for x in spans]==[0]+[x.stop for x in spans[:-1]] and
            spans[-1].stop==n,'QSA_QUERY_GAPS')
    count=len(spans)
    require(len({state_slots[x.sequence] for x in spans})==count and
            all(type(state_slots[x.sequence]) is int and state_slots[x.sequence]>=0 for x in spans),
            'QSA_FRAME_OWNERS')
    table=integers(main.block_table[:count])
    slots=integers(main.slot_mapping[:n])
    seq=integers(side.token_to_req[:n])
    pos=integers(side.logical_positions[:n])
    lengths=integers(side.seq_lens[:count])
    require(len(slots)==len(seq)==len(pos)==n and main.block_table.ndim==2 and
            len(table)==len(lengths)==count and len(set(slots))==n,'QSA_MAIN_COUNT')
    plan=getattr(main,'qsa_request_plan',None)
    if plan is not None:
        require(plan.covered_rows==n and len(plan.requests)==count,'QSA_REQUEST_PLAN')
    pages={}
    result=[]
    for i,span in enumerate(spans):
        length=lengths[i]
        start=length-(span.stop-span.start)
        require(start>=0 and pos[span.start:span.stop]==list(range(start,length))
                and seq[span.start:span.stop]==[i]*(length-start),'QSA_MAIN_POSITION')
        live=(length+PAGE-1)//PAGE
        require(len(table[i])>=live,'QSA_SHORT_TABLE')
        for col,page in enumerate(table[i][:live]):
            require(0<page<len(caches[0]),'QSA_PAGE_RANGE')
            pages.setdefault(page,[]).append((i,col))
        if plan is not None:
            info=plan.requests[i]
            require((info.request_index,info.query_start,info.query_end)==(i,span.start,span.stop)
                    and type(info.is_prefill) is bool,'QSA_PHASE_MISMATCH')
            prefill=info.is_prefill
        else:
            require(span.stop==span.start+1,'QSA_PHASE_UNKNOWN')
            prefill=False
        for q in range(span.start,span.stop):
            block,offset=divmod(pos[q],PAGE)
            require(slots[q]==table[i][block]*PAGE+offset,'QSA_MAIN_DESTINATION')
            owner=Owner(span.sequence,state_slots[span.sequence],slots[q],pos[q])
            result.append(Row(q,i,owner,prefill))
    for r in result:
        require(pages[r.page()]==[(r.request,r.owner.position//PAGE)],'QSA_SHARED_WRITER')
    return tuple(result)


def gbsa_read(rows,indices,counts,block_shape,kw):
    """Check the packed call itself. Only a one-query decoded suffix is handled here."""
    n=len(rows)
    require(n>0 and any(not row.prefill for row in rows) and
            kw.get('layout_q')=='TND' and kw.get('layout_kv')=='PA_BBND' and
            kw.get('layout_sparse_pattern')==4 and kw.get('mask_mode')==1 and
            kw.get('residual_block_mode')==1 and kw.get('quant_mode')==0 and
            list(block_shape)==[1,GROUP] and indices.ndim==3 and indices.shape[1]==n and
            indices.shape[:2]==counts.shape and indices.shape[0]>0,'QSA_GBSA_LAYOUT')
    table=integers(kw['block_table'])
    visible=integers(kw['seqused_kv'])
    require(integers(kw['cu_seqlens_q'])==list(range(n+1)) and
            len(table)==len(visible)==n,'QSA_GBSA_REQUESTS')
    lengths=integers(counts)
    picks=integers(indices)
    selected=[]
    for i,row in enumerate(rows):
        if row.prefill:
            # The per-token fallback may mix prefill with independent decode rows.
            # Only the latter are the subject of this contract.
            continue
        require(visible[i]==row.owner.position+1,'QSA_GBSA_LENGTH')
        block=row.owner.position//PAGE
        require(len(table[i])>block and table[i][block]==row.page(),'QSA_GBSA_PAGE')
        completed=visible[i]//GROUP
        # Only the newest page is eligible. The partial group is implicit
        # in mode 1. Full groups require explicit selection on every KV head.
        common=None
        for sizes,heads in zip(lengths,picks,strict=True):
            size=sizes[i]
            require(0<=size<=len(heads[i]) and
                    all(0<=g<completed for g in heads[i][:size]),'QSA_GBSA_GROUPS')
            index=set(heads[i][:size])
            common=index if common is None else common.intersection(index)
        selected.append(frozenset(pos for pos in range(block*PAGE,visible[i])
                                  if pos//GROUP==completed or pos//GROUP in common))
    return selected
