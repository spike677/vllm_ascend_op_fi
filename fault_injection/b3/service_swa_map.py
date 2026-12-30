"""V4.1 SWA slot proof for a full unsharded eager step."""
import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import require
from .service_position_ops import logical_rows


def _integers(value):
    require(isinstance(value,torch.Tensor) and value.dtype in (torch.int32,torch.int64),
            'TEXT_SWA_INTEGER_LAYOUT')
    return value.detach().cpu().tolist()


def causal_band(swa, window):
    """Only use the reduced reader range for the proven causal, non-rebased MLA path."""
    require(type(window) is int and window>0 and swa.ori_mask_mode==4
            and swa.ori_win_left==window-1 and swa.ori_win_right==0
            and swa.ori_sparse_indices is None and swa.ori_topk_length is None
            and swa.replay_block_table is None and swa.replay_seq_lens is None,
            'TEXT_SWA_CAUSAL_BAND')
    return window-1


def locations(swa, spans, cache, *, window, proof):
    """Tie V1 request order to query ranges, absolute positions and original KV pages."""
    n=swa.num_actual_tokens
    count=swa.num_reqs
    size=swa.storage_block_size
    packed=cache.dtype in (torch.uint8,torch.float8_e4m3fn)
    if packed:
        from .bindings.a5_cache import plane
        plane(cache)
    require(count==len(spans) and type(n) is int and n>0 and type(size) is int and size>0
            and swa.replay_block_table is None and cache.ndim==4
            and cache.shape[1]==size and (packed or
            cache.dtype==torch.bfloat16 and cache.shape[2]==1 and cache.shape[3]>0),
            'TEXT_SWA_LAYOUT_OR_REPLAY')
    if packed:
        require(type(window) is int and window>0 and swa.replay_seq_lens is None,'TEXT_SWA_CAUSAL_BAND')
        left=window-1
    else:
        left=causal_band(swa,window)
    validate_spans(spans,n)
    require([s.start for s in spans]==[0]+[s.stop for s in spans[:-1]] and spans[-1].stop==n,
            'TEXT_SWA_TOKEN_ORDER')
    boundaries=_integers(swa.query_start_loc[:count+1])
    require(boundaries==[0]+[s.stop for s in spans],'TEXT_SWA_REQUEST_ORDER')
    positions=_integers(swa.positions[:n])
    lengths=_integers(swa.seq_lens[:count])
    table=_integers(swa.block_table[:count])
    coords=([list(divmod(slot,size)) for slot in _integers(swa.flat_slot_mapping[:n])]
            if packed else _integers(swa.slot_mapping[:n]))
    require(len(lengths)==len(table)==count and len(positions)==len(coords)==n,'TEXT_SWA_DIMENSIONS')
    # Only the current token destinations are needed. A shared prefix must
    # never turn a valid logical row into another request's physical write.
    owned={}
    for i,part in enumerate(spans):
        length=lengths[i]
        start=length-(part.stop-part.start)
        require(start>=0 and positions[part.start:part.stop]==list(range(start,length)),
                'TEXT_SWA_ABSOLUTE_POSITION')
        for k in range(part.start,part.stop):
            block,off=divmod(positions[k],size)
            require(block<len(table[i]),'TEXT_SWA_PAGE_MISSING')
            page=table[i][block]
            require(0<page<len(cache) and coords[k]==[page,off],'TEXT_SWA_SLOT_MISMATCH')
            require(owned.setdefault(page,(i,block))==(i,block),'TEXT_SWA_SHARED_DESTINATION')
    # Each new query sees [position - left, position]. The union starts at
    # the FIRST query, even during chunked prefill. Never exclude a partial page.
    # A recycled page number may still occur in an older Worker table column.
    live=[]
    stale=0
    witness=None
    for i,row in enumerate(table):
        start=positions[spans[i].start]
        floor=max(0,start-left)
        first=floor//size
        stop=(lengths[i]+size-1)//size
        require(stop<=len(row),'TEXT_SWA_SHORT_TABLE')
        pages=row[first:stop]
        for block,page in enumerate(pages,first):
            require(0<page<len(cache),'TEXT_SWA_READER_PAGE')
            require(page not in owned or owned[page]==(i,block),'TEXT_SWA_SHARED_READER')
        require(len(set(pages))==len(pages),'TEXT_SWA_REPEATED_READER')
        live.append((first,pages))
        for block,page in enumerate(row[:first]):
            if page in owned:
                stale+=1
                if witness is None:
                    witness=dict(reader=i,block=block,page=page,end_exclusive=(block+1)*size,
                                 first_query=start,first_read=floor,writer=list(owned[page]))
    proof.update(left=left,live=live,stale=stale,witness=witness,lengths=lengths,boundaries=boundaries)
    return coords


def check_reader(swa,window,proof,kw):
    """Check the actual native call, including the live table after the stream join."""
    left=causal_band(swa,window)
    require(left==proof['left'] and kw.get('ori_mask_mode')==4 and
            kw.get('ori_win_left')==left and kw.get('ori_win_right')==0 and
            kw['ori_sparse_indices'] is None and kw['ori_topk_length'] is None,
            'TEXT_SWA_MASK_DRIFT')
    require(_integers(kw['seqused_ori_kv'])==proof['lengths'] and
            _integers(kw['cu_seqlens_q'])==proof['boundaries'],'TEXT_SWA_RANGE_DRIFT')
    rows=_integers(kw['ori_block_table'])
    require(len(rows)==len(proof['live']) and all(row[first:first+len(pages)]==pages
            for row,(first,pages) in zip(rows,proof['live'])),'TEXT_SWA_TABLE_DRIFT')


def operands(full_pair, live_pair, positions, spans, rule):
    """Read each donor from the full registered table, including outside this prefill chunk."""
    full_cos,full_sin=full_pair
    cos,sin=live_pair
    require(positions.ndim==1 and cos.ndim==4 and cos.shape==sin.shape and cos.shape[:3]==(len(positions),1,1) and cos.size(-1)>0
            and full_cos.shape==full_sin.shape and full_cos.shape[1:]==cos.shape[1:]
            and all(t.dtype==cos.dtype and t.device==positions.device
                    for t in (full_cos,full_sin,cos,sin)), 'TEXT_SWA_TABLE')
    stride=full_cos.stride(0)*full_cos.element_size()
    require(full_cos.stride()==full_sin.stride(),'TEXT_SWA_STRIDE')
    donors=logical_rows(positions,spans,len(full_cos),rule,stride=stride)
    result=[]
    for table,current in ((full_cos,cos),(full_sin,sin)):
        require(torch.equal(current,table[positions.long()]),'TEXT_SWA_SOURCE')
        result.append(table[donors.long()])
    return result[0],result[1],donors
