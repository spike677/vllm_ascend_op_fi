"""Paired FIA calls on a private, logically identical per-request history."""
from functools import partial

import torch

from ..service_projection import require
from .guards import recomputed
from .paged import addresses, gather, pages, same


def compare(original, control, alternate):
    """Exclude layout drift, signed zero alone and changes outside the paired calls."""
    require(all(t.shape == original.shape and t.device == original.device and
                t.dtype == torch.bfloat16 and torch.isfinite(t).all()
                for t in (original,control,alternate)), 'TILING_RESULT')
    anchor = original.contiguous().view(torch.int16) == control.contiguous().view(torch.int16)
    delta = control != alternate
    selected = delta & anchor
    changed = int(selected.sum())
    facts = dict(anchored=int(anchor.sum()), differences=int(delta.sum()), changed=changed)
    return (torch.where(selected,alternate,original) if changed else original), facts


def repage(t, width):
    n,h,d = t.shape
    blocks = (n+width-1)//width
    private = t.new_zeros((blocks*width,h,d))
    private[:n].copy_(t)
    return private.view(blocks,width,h*d)


def decode(fia, q, k, v, scale, width, *, original=128):
    """One terminal query sees the full prefix. Tail padding is never visible."""
    n,kv,d = k.shape
    require(width>0 and original>0 and n>width and original!=width and len(q)==1, 'TILING_PAGE_WIDTH')
    def run(size):
        key,value = repage(k,size),repage(v,size)
        table = torch.arange(len(key),dtype=torch.int32,device=q.device).reshape(1,-1)
        def invoke():
            return fia(q.view(1,q.size(1),1,d),key,value,num_heads=q.size(1),
                       num_key_value_heads=kv,scale=scale,input_layout='BNSD',
                       block_size=size,block_table=table,actual_seq_lengths_kv=[n])[0].reshape_as(q)
        return repeat(invoke)
    return run(original),run(width)


def repeat(run):
    first = run()
    require(same(first,run()),'TILING_UNSTABLE')
    return first


def prefill(fia, q, k, v, scale, tile, mask, *, original=128):
    """Right-aligned causality. At local row i the final visible key is prefix+start+i."""
    prefix = len(k)-len(q)
    require(prefix>=0 and len(q)>1 and tile>0 and mask is not None, 'TILING_PREFIX')
    def run(step):
        parts = []
        for start in range(0,len(q),step):
            end = min(start+step,len(q))
            stop = prefix+end
            parts.append(fia(q[start:end],k[:stop],v[:stop],num_heads=q.size(1),
                             num_key_value_heads=k.size(1),scale=scale,input_layout='TND',
                             block_size=original,actual_seq_lengths=[end-start],
                             actual_seq_lengths_kv=[stop],atten_mask=mask,sparse_mode=3)[0])
        return torch.cat(parts)
    return repeat(partial(run,len(q))),repeat(partial(run,min(tile,len(q)-1)))


def partition_swa(native, q, kw, output, proof, tile, metadata=None):
    """TND causal SWA without compressed KV. Each prefix retains the native window and sink."""
    t = len(q)
    lengths=proof['lengths']
    if len(lengths)>1:
        edges=proof['boundaries']
        table=kw['ori_block_table']
        require(len(edges)==len(lengths)+1 and edges[0]==0 and edges[-1]==t
                and len(table)>=len(lengths),'MASS_TILING_BATCH')
        parts,stats=[],[]
        for i,n in enumerate(lengths):
            start,end=edges[i:i+2]
            require(end>start,'MASS_TILING_BATCH')
            sub=dict(kw,ori_block_table=table[i:i+1])
            local=dict(proof,lengths=[n],boundaries=[0,end-start])
            result,row=partition_swa(native,q[start:end],sub,output[start:end],local,tile,metadata)
            parts.append(result)
            stats.append(row)
        return aggregate(output,parts,stats)
    if t<=1:
        return output,dict(changed=0)
    n, = proof['lengths']
    require(n>=t and tile>0 and kw['cmp_mask_mode']==0 and
            all(kw.get(key) is None for key in ('cmp_residual_kv','seqused_cmp_kv','cmp_block_table'))
            and proof['boundaries']==[0,t] and kw['ori_win_right']==0, 'MASS_TILING_PREFIX')
    if metadata is None:
        metadata=torch.ops._C_ascend.npu_sparse_flash_mla_metadata
    def invoke(start,end):
        stop=n-t+end
        seq=kw['seqused_ori_kv'].new_tensor([stop])
        cu=kw['cu_seqlens_q'].new_tensor([0,end-start])
        config={k:kw[k] for k in ('ori_mask_mode','ori_win_left','ori_win_right',
                                  'cmp_mask_mode','cmp_ratio','layout_q','layout_kv')}
        config.update(cu_seqlens_q=cu,seqused_ori_kv=seq)
        desc=metadata(q.size(1),1,q.size(2),**config,batch_size=1,max_seqlen_q=end-start,
                      max_seqlen_ori_kv=stop,max_seqlen_cmp_kv=0,ori_topk=0,cmp_topk=0,
                      has_ori_kv=True,has_cmp_kv=False)
        return native(q[start:end],**dict(kw,**config,metadata=desc))[0]
    step=min(tile,t-1)
    def split():
        return torch.cat([invoke(i,min(i+step,t)) for i in range(0,t,step)])
    control=repeat(partial(invoke,0,t))
    private,facts=compare(output,control,repeat(split))
    facts.update(query=t,history=n,original=t,alternate=step,operator='npu_sparse_flash_mla',
                 layout='TND',left=proof['left'],sink_once=True,repeat_exact=True,cache_writes=0)
    return private,facts


def aggregate(output,parts,stats):
    # Retain a measured example even if neither tiling changed a single bit.
    example=max(stats,key=lambda r:(bool(r['changed']),r.get('repeat_exact',False),r.get('history',0)))
    facts=example.copy()
    for key in ('anchored','differences','changed'):
        facts[key]=sum(row.get(key,0) for row in stats)
    facts.update(requests=len(stats),changed_requests=sum(bool(r['changed']) for r in stats),
                 paired_requests=sum(bool(r.get('repeat_exact')) for r in stats),
                 max_history=max(r.get('history',0) for r in stats))
    return (torch.cat(parts) if facts['changed'] else output),facts


def observe_layer(owner,path,facts,code):
    # Two bounded examples per layer. A later equal decode must not erase a hit.
    previous=owner.details.get(path,{})
    hit=code=='CHANGED'
    row=dict(facts,code=code,hits=previous.get('hits',0)+int(hit),
             skips=previous.get('skips',0)+int(not hit))
    row['last_hit' if hit else 'last_skip']=dict(facts,code=code)
    other='last_skip' if hit else 'last_hit'
    if other in previous:
        row[other]=previous[other]
    owner.details[path]=row
    if not hit:
        owner.stats.record(code,path=path,**facts)


def history(a,meta,params,n,t,*,request=0,start=0):
    key,value,size,blocks,_ = params
    require(size>0 and n>=t and a.sliding_window is None, 'TILING_LAYOUT')
    if blocks is None:
        require(n==t and t>1 and len(key)>=start+t and len(value)>=start+t,'TILING_DENSE')
        return key[start:start+t].contiguous(),value[start:start+t].contiguous()
    k,v = pages(a)
    require(k.shape[1]==size and blocks.dtype in (torch.int32,torch.int64) and
            blocks.data_ptr()==meta.block_tables.data_ptr() and
            (key.data_ptr(),value.data_ptr())==(k.data_ptr(),v.data_ptr()),'TILING_READER')
    _,ids = addresses(blocks[request],n,size,len(k),int(meta.slot_mapping[start+t-1]),None)
    return gather(k,ids,0,n),gather(v,ids,0,n)


def params(owner,path,base,*args,**kwargs):
    value = base(*args,**kwargs)
    if owner.active() and owner.source is not None and owner.source[0]==path:
        owner.source[1].append(value)
    return value


def forward(owner,path,a,base,query,key,value,kv_cache,attn_metadata,output):
    meta = attn_metadata
    def native():
        return base(query,key,value,kv_cache,meta,output)
    if not owner.active():
        return native()
    t = int(meta.num_actual_tokens)
    paged = owner.spec.mode=='paged_blocksize_tiling'
    if (paged and meta.attn_state.name!='DecodeOnly') or (not paged and t<=1):
        return native()
    calls = []
    previous = owner.source
    owner.source = (path,calls)
    try:
        result = native()
    finally:
        owner.source = previous
    if not calls:
        observe_layer(owner,path,dict(changed=0),'FIA_READER_ABSENT')
        return result
    spans = tuple(owner.spans(len(query)))
    observed, = calls
    dim = a.head_size
    require(spans and spans[0].start==0 and spans[-1].stop==t
            and all(x.stop==y.start for x,y in zip(spans,spans[1:]))
            and [s.stop for s in spans]==list(meta.actual_seq_lengths_q)[:len(spans)]
            and len(observed[4])>=len(spans)
            and meta.causal and not getattr(meta,'uses_pcp_sharded_layout',False)
            and query.dtype==torch.bfloat16 and owner.reader is None,'TILING_SEQUENCE')
    gain = owner.spec.gain
    size = int(observed[2])
    # The direct TND branch may report zero for its unused page argument.
    if not paged and observed[3] is None and not size:
        size=int(a.key_cache.shape[2 if getattr(a,'use_bnsd_kv_cache',False) else 1])
    stats,parts=[],[]
    for i,s in enumerate(spans):
        length = s.stop-s.start
        n = length if observed[3] is None and not paged else int(observed[4][i])
        src=result[s.start:s.stop]
        if ((paged and (length!=1 or n<=gain or size==gain)) or (not paged and length<=1)):
            parts.append(src)
            stats.append(dict(changed=0,query=length,history=n,original=size if paged else length,
                              alternate=gain if paged else 0,repeat_exact=False,cache_writes=0))
            continue
        k,v = history(a,meta,observed,n,length,request=i,start=s.start)
        q = query[s.start:s.stop].contiguous()
        require(q.shape==(length,a.num_heads,dim) and k.shape==v.shape==(n,a.num_kv_heads,dim)
                and k.dtype==v.dtype==q.dtype and q.device==k.device==v.device and
                all(torch.isfinite(z).all() for z in (q,k,v)), 'TILING_INPUT')
        from torch_npu import npu_fused_infer_attention_score as fia
        pair = (decode(fia,q,k,v,a.scale,gain,original=size) if paged else
                prefill(fia,q,k,v,a.scale,gain,meta.attn_mask,original=size))
        private,facts = compare(src.reshape_as(q),*pair)
        facts.update(query=length,history=n,original=size if paged else length,
                     alternate=gain if paged else min(gain,length-1),
                     operator='npu_fused_infer_attention_score',layout='BNSD' if paged else 'TND',
                     repeat_exact=True,cache_writes=0)
        parts.append(private.reshape_as(src))
        stats.append(facts)
    private,facts=aggregate(result[:t],parts,stats)
    facts.update(q_heads=a.num_heads,kv_heads=a.num_kv_heads)
    if not facts['changed']:
        observe_layer(owner,path,facts,'NO_TILING_DELTA')
        return result
    proposed = result.clone()
    proposed[:t].copy_(private.reshape_as(proposed[:t]))
    owner.reader = dict(path=path,private=private.flatten(1),facts=facts)
    return proposed


def sigmoid(owner,path,base,*args,**kwargs):
    value = base(*args,**kwargs)
    if owner.active() and owner.reader is not None and owner.reader['path']==path:
        f = owner.reader
        f['gate'] = value[0][:len(f['private'])].clone()
    return value


def consume(owner,path,base,x,*args,**kwargs):
    f = owner.reader if owner.active() and owner.reader and owner.reader['path']==path else None
    if f is not None:
        owner.reader = None
        private = f['private']
        current = x[:len(private)]
        if owner.module.branch=='direct_attention_denominator':
            require(same(current,private),'TILING_DIRECT_READER')
        else:
            require('gate' in f and recomputed(current,f['gate'].sigmoid()*private),
                    'TILING_GATE_READER')
    value = base(x,*args,**kwargs)
    if f is not None:
        observe_layer(owner,path,dict(f['facts'],reader='o_proj'),'CHANGED')
        owner.record(f['path'],published=1,consumed=1,gated=int('gate' in f),direct=int('gate' not in f))
    return value


def install(owner):
    for path,m in owner.items:
        a = m.attn.impl
        owner._bind(a,'forward_impl',partial(forward,owner,path,a))
        owner._bind(a,'_get_fia_params',partial(params,owner,path))
        if owner.module.branch=='standard_attention_denominator':
            owner._bind(m.output_gate_proj,'forward',partial(sigmoid,owner,path))
        owner._bind(m.o_proj,'forward',partial(consume,owner,path))
