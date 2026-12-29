"""Recover one logical key set from the actual paged GBSA/MLA operands."""
from bisect import bisect_right

import torch

from .quant_squeeze_v2 import require
from .service_qsa_pages import integers


def standard_keys(groups, visible):
    # GBSA residual_block_mode 1 appends the incomplete group implicitly.
    full = visible // 4
    require(all(type(g) is int and 0 <= g < full for g in groups)
            and len(set(groups)) == len(groups), 'MASS_STANDARD_GROUPS')
    return [4*g+i for g in groups for i in range(4)] + list(range(full*4, visible))


def union_keys(groups, bits, lane, visible):
    # Union masks pack a bit per request-local query lane, not per KV head.
    require(0 <= lane < 8 and len(bits) == len(groups)*4, 'MASS_UNION_MASK')
    out = [4*g+i for j,g in enumerate(groups) for i in range(4)
           if int(bits[4*j+i]) & (1 << lane)]
    require(all(0 <= k < visible for k in out) and len(set(out)) == len(out),
            'MASS_UNION_KEYS')
    return out


def locate(cu, row, lanes):
    require(cu[0] == 0 and 0 <= row < cu[-1] and all(a < b for a,b in zip(cu,cu[1:])),
            'MASS_SPAN_ORDER')
    i = bisect_right(cu, row)-1
    base = sum((cu[j+1]-cu[j]+lanes-1)//lanes for j in range(i))
    section, lane = divmod(row-cu[i], lanes)
    return i,base+section,lane


def gbsa_support(indices,counts,blocks,kw,local,position):
    union = list(blocks) == [8,4]
    lanes = 8 if union else 1
    require((union or list(blocks)==[1,4]) and kw['layout_sparse_pattern']==4
            and kw['layout_q']=='TND' and kw['layout_kv']=='PA_BBND'
            and kw['quant_mode']==0 and kw['mask_mode']==(3 if union else 1)
            and kw['residual_block_mode']==(0 if union else 1)
            and indices.ndim==3 and counts.shape==indices.shape[:2] and len(indices)>0,
            'MASS_GBSA_MODE')
    cu = integers(kw['cu_seqlens_q'])
    seq, group, lane = locate(cu,local,lanes)
    lengths = integers(kw['seqused_kv'])
    require(len(lengths)==len(cu)-1==len(kw['block_table'])
            and lengths[seq]-(cu[seq+1]-local)==position and group < indices.shape[1],
            'MASS_GBSA_POSITION')
    result = None
    valid = integers(counts[:,group])
    for head,size in enumerate(valid):
        require(0 <= size <= indices.shape[2], 'MASS_SPARSE_COUNT')
        used = integers(indices[head,group,:size])
        if union:
            mask = kw['attn_mask']
            require(mask.ndim==3 and mask.shape[:2]==counts.shape and mask.shape[-1]>=size*4
                    and mask.dtype in (torch.int8, torch.uint8, torch.int32), 'MASS_EXACT_MASK')
            keys = union_keys(used,mask[head,group,:size*4].detach().cpu().tolist(),lane,position+1)
        else:
            keys = standard_keys(used,position+1)
        require(result is None or result==keys,'MASS_HEAD_SELECTION')
        result = keys
    return seq, result, 'gbsa_union' if union else 'gbsa'


def read_pages(pair, table, seq, ordered, *, expected, offset=0, allow_zero=False, packed=False):
    """Check every selected page against this request. Never flatten the backing pool."""
    key,value = pair
    require(key.ndim==4 and key.shape==value.shape and key.device==value.device and
            (key is value if packed else key.dtype==value.dtype==torch.bfloat16) and len(ordered)>0 and
            len(set(ordered))==len(ordered) and table.ndim==2 and 0<=seq<len(table),
            'MASS_PAGED_KV')
    page_size=key.shape[1]
    row=integers(table[seq])
    rows=[divmod(p-offset,page_size) for p in ordered]
    require(all(0 <= i < min(len(row),len(expected)) and row[i]==expected[i]
                and (0 if allow_zero else 1) <= row[i] < len(key) for i,_ in rows),
            'MASS_PAGE_OWNER')
    pages = {i:row[i] for i,_ in rows}
    require(len(pages)==len(set(pages.values())), 'MASS_PAGE_ALIAS')
    phys = [row[i] for i,_ in rows]
    cols = [j for _,j in rows]
    index = (torch.tensor(phys,dtype=torch.long,device=key.device),
             torch.tensor(cols,dtype=torch.long,device=key.device))
    if packed:
        from .bindings.a5_cache import plane,expand
        k=expand(plane(key)[index],'win')
    else:
        k = key[index]
    v = k if key is value else value[index]
    return k,v,[(i,pages[i]) for i in sorted(pages)]
