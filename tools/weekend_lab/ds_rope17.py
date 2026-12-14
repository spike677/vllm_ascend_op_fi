"""Observe the first SWA K view, its single in-place write and its active page reader."""
import hashlib
from pathlib import Path
import torch
from routing_probe import digest

SOURCE='9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579'

def rewrite(mode,x,c,s):
    assert c.shape==s.shape and c.shape[0]==x.shape[0]
    if mode==15:
        assert x.shape[0]==64 and x.is_contiguous()
        return x.clone(),c,s
    assert mode==6 and x.shape[0]==4098
    co,si=c.clone(),s.clone()
    co[4096:]=c[:2]
    si[4096:]=s[:2]
    return x,co,si

def install(ev,pins,model,cfg,mode,live):
    from vllm_ascend.attention import dsa_v41 as ds
    assert hashlib.sha256(Path(ds.__file__).read_bytes()).hexdigest()==SOURCE
    assert mode in (15,6) and cfg.compress_ratios[0]==0
    name,=[k for k,m in model.named_modules() if k.endswith('.layers.0.self_attn')]
    attn=model.get_submodule(name)
    target=attn.dsa_attn.swa_cache_layer.kv_cache[0]
    n=64 if mode==15 else 4098
    state={}
    ev.update(site=name+'.kv_norm',n=n,shapes=[],scatter=0,mla=0)
    def layer(base,positions,*a,**kw):
        state['active']=positions.numel()==n and positions.flatten().cpu().tolist()==list(range(n))
        ev['positions']=list(positions.shape)
        try:return base(positions,*a,**kw)
        finally:state['active']=False
    def rotary(base,x,c,s,*a,**kw):
        if not state.get('active'):return base(x,c,s,*a,**kw)
        ev['shapes'].append(list(x.shape))
        if (ev['calls'] or list(x.shape)!=[n,1,1,512] or kw.get('negate_sin') or
                kw.get('rotary_mode')!='interleave' or list(c.shape)!=[n,1,1,64] or c.shape!=s.shape):
            return base(x,c,s,*a,**kw)
        ev['calls']=1
        y,co,si=rewrite(mode,x,c,s) if live else (x,c,s)
        before=x.clone()
        state['x']=x
        ev.update(detached=y.data_ptr()!=x.data_ptr(),offset=x.storage_offset(),stride=list(x.stride()),
                  original=digest(before),dtype=str(x.dtype))
        if mode==6:
            def pair(u,v,i):return digest(torch.stack([u[i],v[i]]))
            ev['table']=[pair(c,s,i) for i in (0,1,4095,4096,4097)]
            ev['used']=[pair(co,si,i) for i in (4095,4096,4097)]
            ev['prefix']=torch.equal(co[:4096],c[:4096]) and torch.equal(si[:4096],s[:4096])
        # Exactly one original operator invocation. The consumer keeps its original view.
        ret=base(y,co,si,*a,**kw)
        ev.update(rotated=digest(y),seen=digest(x),mutated=int((y!=before).sum().item()))
        ev.update(prefix_rotated=digest(y[:-2]),tail_rotated=[digest(y[-2]),digest(y[-1])],
                  input_tail=[digest(before[-2]),digest(before[-1])])
        if live:
            if mode==15:delta=(x!=y).sum()
            else:delta=(co!=c).sum()+(si!=s).sum()
            ev.update(writes=1,changed=int(delta.item()))
        return ret
    def scatter(base,cache,idx,values):
        result=base(cache,idx,values)
        if not state.get('active') or cache.data_ptr()!=target.data_ptr() or 'x' not in state:return result
        ev['scatter']+=1
        x=state['x']
        ev.update(alias=values.data_ptr()==x.data_ptr(),value_shape=list(values.shape),scattered=digest(values))
        if list(values.shape)==[n,512] and list(idx.shape)==[n,2]:
            state['slots']=idx[-3:].cpu().tolist()
        else:ev['index_shape']=list(idx.shape)
        return result
    def consume(base,q,*a,**kw):
        cache=kw.get('ori_kv')
        if (not state.get('active') or cache is None or cache.data_ptr()!=target.data_ptr()
                or 'slots' not in state):return base(q,*a,**kw)
        ev['mla']+=1
        slots=state['slots']
        try:
            assert kw['cmp_ratio']==0 and kw['layout_kv']=='PA_BBND'
            assert kw['cu_seqlens_q'].cpu().tolist()==[0,n] and kw['seqused_ori_kv'].cpu().tolist()==[n]
            table=kw['ori_block_table'][0].cpu().tolist()
            assert list(cache.shape[1:])==[128,1,512]
            assert slots==[[table[i//128],i%128] for i in range(n-3,n)]
            assert all(0<p<len(cache) for p,s in slots)
            used=torch.stack([cache[p,s,0] for p,s in slots])
            assert torch.equal(used,state['x'][-3:,0,0])
            ev.update(slots=slots,tail=digest(used))
        except (AssertionError,IndexError):
            ev.update(gap='SLOT_OR_READER',observed=slots)
        out=base(q,*a,**kw)
        if not ev.get('gap'):
            ev.update(output=digest(out[0]),reads=1)
            ev['consumers'].append('scatter_cache_sk -> npu_sparse_flash_mla')
        return out
    pins.bind(attn,'forward',layer)
    pins.bind(torch.ops._C_ascend,'inplace_partial_rotary_mul',rotary)
    pins.bind(ds,'scatter_cache_sk',scatter)
    pins.bind(torch.ops._C_ascend,'npu_sparse_flash_mla',consume)
