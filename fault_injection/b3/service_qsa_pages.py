"""Prove main (uncompressed) QSA addresses and the actual GBSA input range."""
from dataclasses import dataclass

import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import require
from .service_alias import Owner


def integers(t):
    require(isinstance(t,torch.Tensor) and t.dtype in (torch.int32,torch.int64),'QSA_PAGE_TYPE')
    return t.detach().cpu().tolist()


def geometry(caches):
    key,value=caches
    require(key.ndim==4 and key.shape==value.shape and key.shape[1]>0 and
            key.shape[0]>1 and key.shape[2]>0 and key.shape[3]>0 and
            key.dtype==value.dtype==torch.bfloat16 and key.device==value.device,
            'QSA_MAIN_LAYOUT')
    heads,width=key.shape[-2:]
    for cache in caches:
        require(not cache.requires_grad and cache.stride(-1)==1 and
                (heads==1 or cache.stride(2)==width) and cache.stride(1)>=heads*width and
                cache.stride(0)>=cache.shape[1]*cache.stride(1),'QSA_MAIN_STRIDE')
    # Physical pool pages may be packed with unrelated owners. Check the byte
    # intervals of the actual K and V descriptors, without reading the pool.
    if key.untyped_storage().data_ptr()==value.untyped_storage().data_ptr():
        require(key.stride(0)==value.stride(0),'QSA_MAIN_POOL')
        pitch=key.stride(0)
        delta=(value.storage_offset()-key.storage_offset())%pitch
        def extent(t):
            return (t.shape[1]-1)*t.stride(1)+heads*width
        require(extent(key)<=delta and delta+extent(value)<=pitch,'QSA_MAIN_OVERLAP')
    return dict(shape=list(key.shape),key=list(key.stride()),value=list(value.stride()),
                dtype=str(key.dtype))


def _lanes(pair,recurrent):
    for t in pair:
        unit=t.element_size()
        start=t.data_ptr()
        pitch=t.stride(0)*unit
        size=(t[0].numel() if recurrent else (t.shape[1]-1)*t.stride(1)+t.shape[2]*t.shape[3])*unit
        stop=start+(t.shape[0]-1)*pitch+size
        require(start and pitch>0 and stop<=t.untyped_storage().data_ptr()+t.untyped_storage().nbytes(),
                'CACHE_OUTSIDE_POOL')
        yield t.device,start,stop,pitch,size


def _intersects(a,b):
    device,start,stop,pitch,size=a
    other,left,right,step,length=b
    if device!=other or stop<=left or start>=right:
        return False
    offset=(start-left)%pitch
    return step!=pitch or not (length<=offset and offset+size<=pitch)


def distinct_pools(pools, *, recurrent=False):
    """Within one allocation group no two owners may share page lanes."""
    lanes=[]
    for pair in pools:
        if recurrent:
            from .service_gdn import layout
            layout(*pair)
        else:
            geometry(pair)
        for lane in _lanes(pair,recurrent):
            require(all(item[0]==lane[0] for item in lanes),'CACHE_POOL_DEVICE')
            require(not any(_intersects(lane,item) for item in lanes),'CACHE_LAYER_OVERLAP')
            lanes.append(lane)


def shared_names(pools):
    """Return just the owners needing a scheduler-group proof."""
    by_name={name:tuple(_lanes(pair,recurrent)) for name,(pair,recurrent) in pools.items()}
    shared=set()
    earlier={}
    for name,lanes in by_name.items():
        for key,prior in earlier.items():
            if any(_intersects(a,b) for a in lanes for b in prior):
                shared.update((key,name))
        earlier[name]=lanes
    return shared


def slab_partition(layout,groups,blocks,pools):
    """Validate actual slot-relative offsets, including already sliced allocations."""
    require(layout is not None and layout.num_blocks==blocks>1,'CACHE_SLAB_BLOCKS')
    whole,conv,ssm=(layout.region(n) for n in ('r0','r1','r2'))
    stride=whole.block_stride
    require(stride==conv.block_stride==ssm.block_stride and whole.offset==conv.offset==0 and
            0<conv.page_size_bytes<=ssm.offset and ssm.offset+ssm.page_size_bytes<=stride,'CACHE_SLAB_STRIDE')
    slots={}
    occupied=set()
    plan={}
    for name,(pair,recurrent) in pools.items():
        owner=layout.owner(name)
        group,slot=owner.group_id,owner.slot
        require(owner.layer_name==name and type(group) is int and 0<=group<len(groups)
                and type(slot) is int and 0<=slot<layout.slot_count
                and [i for i,g in enumerate(groups) if name in g.layer_names]==[group]
                and (group,slot) not in occupied,'CACHE_SLAB_OWNER')
        occupied.add((group,slot))
        first,second=pair
        a,b=_lanes(pair,recurrent)
        start=first.data_ptr()
        require(first.device==second.device and len(first)==len(second) and len(first)%blocks==0,
                'CACHE_SLAB_VIEW')
        ratio=len(first)//blocks
        if recurrent:
            from .service_gdn import layout as state_layout
            state_layout(*pair)
            require(owner.role=='gdn' and ratio==1 and a[3]==b[3]==stride and
                    a[4]<=conv.page_size_bytes and b[4]<=ssm.page_size_bytes and
                    second.data_ptr()-start==ssm.offset,'CACHE_SLAB_STATE')
        else:
            geometry(pair)
            require(owner.role=='qsa_main' and owner.spec.block_size==first.shape[1]*ratio and
                    a[3]==b[3]==a[4]+b[4] and ratio*a[3]==stride and
                    second.data_ptr()-start==a[4],'CACHE_SLAB_MAIN')
        base=(first.device,start)
        require(slots.setdefault(slot,base)==base,'CACHE_SLAB_BASE')
        plan[name]=[group,slot,ratio]
    ordered=sorted(start for _,start in slots.values())
    require(len({device for device,_ in slots.values()})==1 and
            all(a+stride*blocks<=b for a,b in zip(ordered,ordered[1:])),'CACHE_SLAB_SLOT')
    return plan


def live_blocks(meta,bindings,blocks,counts):
    """One read per distinct metadata object. Compare manager IDs, never kernel IDs."""
    seen={}
    groups={}
    total=sum(counts)
    for name,(group,ratio,side,page_size) in bindings.items():
        main=meta[name]
        aux=meta[side] if side else None
        key=(id(main),id(aux),ratio,page_size)
        if key not in seen:
            require(main.num_actual_tokens==total,'CACHE_SLAB_ROWS')
            if side:
                require(aux.num_actual_tokens==total,'CACHE_SLAB_ROWS')
                lengths=integers(aux.seq_lens[:len(counts)])
                table=integers(main.block_table[:len(counts)])
                pages=[]
                for row,length,n in zip(table,lengths,counts,strict=True):
                    end=(length+page_size-1)//page_size
                    require(length>=n and len(row)>=end and all(0<p<blocks*ratio for p in row[:end]),
                            'CACHE_SLAB_TABLE')
                    pages.extend(p//ratio for p in row[:end])
                require(len(lengths)==len(counts),'CACHE_SLAB_TABLE')
            else:
                require(main.num_spec_decodes==0 and main.num_decodes+main.num_prefills==len(counts),
                        'CACHE_SLAB_DECODE')
                # The optional checkpoint exporter writes additional state pages.
                # The ordinary state vector cannot prove their ownership.
                require(getattr(main,'checkpoint',None) is None,'CACHE_SLAB_CHECKPOINT_UNVERIFIED')
                pages=integers(main.non_spec_state_indices_tensor)
                require(len(pages)==len(counts) and len(set(pages))==len(pages),'CACHE_SLAB_STATES')
            require(pages and all(type(p) is int and 0<p<blocks for p in pages),'CACHE_SLAB_PAGE')
            seen[key]=tuple(pages)
        require(groups.setdefault(group,seen[key])==seen[key],'CACHE_SLAB_GROUP')
    used=set()
    result={}
    for group,pages in groups.items():
        require(used.isdisjoint(pages),'CACHE_SLAB_COLLISION')
        used.update(pages)
        result[str(group)]=sorted(set(pages))
    return result


@dataclass(frozen=True)
class Row:
    query: int
    request: int
    owner: Owner
    prefill: bool
    page_size: int

    def slot(self):
        return self.owner.cache_slot

    def page(self):
        return self.slot()//self.page_size


def main_rows(main,side,spans,state_slots,caches):
    """Only current request suffixes may be written. Prefix-only pages may be shared."""
    geometry(caches)
    page_size=caches[0].shape[1]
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
        live=(length+page_size-1)//page_size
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
            block,offset=divmod(pos[q],page_size)
            require(slots[q]==table[i][block]*page_size+offset,'QSA_MAIN_DESTINATION')
            owner=Owner(span.sequence,state_slots[span.sequence],slots[q],pos[q])
            result.append(Row(q,i,owner,prefill,page_size))
    for r in result:
        require(pages[r.page()]==[(r.request,r.owner.position//page_size)],'QSA_SHARED_WRITER')
    return tuple(result)


def gbsa_read(rows,indices,counts,block_shape,kw):
    """Check the packed call itself. Only a one-query decoded suffix is handled here."""
    n=len(rows)
    require(len(block_shape)==2 and int(block_shape[1])>0,'QSA_GBSA_BLOCK')
    group=int(block_shape[1])
    require(n>0 and any(not row.prefill for row in rows) and
            kw.get('layout_q')=='TND' and kw.get('layout_kv')=='PA_BBND' and
            kw.get('layout_sparse_pattern')==4 and kw.get('mask_mode')==1 and
            kw.get('residual_block_mode')==1 and kw.get('quant_mode')==0 and
            int(block_shape[0])==1 and indices.ndim==3 and indices.shape[1]==n and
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
        page_size=row.page_size
        block=row.owner.position//page_size
        require(len(table[i])>block and table[i][block]==row.page(),'QSA_GBSA_PAGE')
        completed=visible[i]//group
        # Only the newest page is eligible. The partial group is implicit
        # in mode 1. Full groups require explicit selection on every KV head.
        common=None
        for sizes,heads in zip(lengths,picks,strict=True):
            size=sizes[i]
            require(0<=size<=len(heads[i]) and
                    all(0<=g<completed for g in heads[i][:size]),'QSA_GBSA_GROUPS')
            index=set(heads[i][:size])
            common=index if common is None else common.intersection(index)
        selected.append(frozenset(pos for pos in range(block*page_size,visible[i])
                                  if pos//group==completed or pos//group in common))
    return selected
