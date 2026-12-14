"""V4.1 micro. Preserve the live page and substitute a private page for one SMLA read."""
import hashlib
from pathlib import Path
import torch,torch_npu
from routing_probe import digest,same

SOURCE='9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579'

def coordinates(slots,n,block):
    assert len(slots)==n==64 and block>=64
    page=slots[0][0]
    assert page>=0 and slots==[[page,i] for i in range(n)]
    return page

def modify(x,mode):
    assert x.shape==(64,512) and x.dtype==torch.bfloat16 and torch.isfinite(x).all().item()
    y=x.clone()
    if mode==14:
        rotary=x[:,-64:].float()
        step=rotary.abs().amax(-1,keepdim=True)/127
        assert torch.all(step>0).item()
        y[:,-64:]=((rotary/step).round().clamp(-127,127)*step).to(x)
    elif mode==41:y[:,-1]=0
    elif mode==40:
        y[-2]=x[-1]
        y[-1]=x[-2]
    else:raise ValueError(mode)
    return y

def input20(ev,pins,model,live):
    site,=[n for n,m in model.named_modules() if n.endswith('.layers.1.self_attn.indexer.wq_b')]
    mod=model.get_submodule(site)
    ev.update(site=site,shapes=[])
    capture={}
    def quant(base,*a,**kw):
        q,s=base(*a,**kw)
        if a and a[0].ndim==2 and a[0].shape==q.shape and q.shape[0]==64:
            capture.update(x=a[0],q=q,s=s)
        return q,s
    def wrapped(base,*args,**kw):
        if len(args)<2 or not same(args[1],mod.weight) or ev['calls']:return base(*args,**kw)
        x=args[0]
        ev['shapes'].append(list(x.shape))
        if x.ndim!=2 or x.shape[0]!=64 or x.dtype!=torch.int8:return base(*args,**kw)
        ev.update(calls=1,before=digest(x),source=digest(x[-2]))
        if ev['mode']==37:
            from qround17 import floor_only
            s=kw.get('pertoken_scale')
            if not capture or not same(x,capture['q']) or not same(s,capture['s']):
                ev['gap']='OPERAND_PAIR'
                return base(*args,**kw)
            if not (s>0).all().item() or not torch.isfinite(s).all().item():
                ev['gap']='NONPOSITIVE_SCALE'
                return base(*args,**kw)
            alt,skipped=floor_only(capture['x'],x,s)
            delta=alt.short()-x.short()
            assert ((delta==0)|(delta==-1)).all().item()
            ev.update(lowered=int((delta==-1).sum().item()),skipped=skipped,
                      scale_before=digest(s),expected=digest(alt))
        else:
            alt=x.clone()
            alt[-1].copy_(x[-2])
        changed=int((x!=alt).sum().item())
        if not changed:return base(*args,**kw)
        actual=alt if live else x
        if live:ev.update(writes=1,changed=changed)
        ev['used']=digest(actual)
        result=base(actual,*args[1:],**kw)
        assert digest(x)==ev['before'] and digest(actual)==ev['used']
        if ev['mode']==37:
            ev['scale_after']=digest(kw['pertoken_scale'])
            assert ev['scale_before']==ev['scale_after']
        ev.update(reads=1,output=digest(result),last=digest(actual[-1]),preserved=True)
        ev['consumers'].append('npu_quant_matmul')
        return result
    if ev['mode']==37:pins.bind(torch_npu,'npu_dynamic_quant',quant)
    pins.bind(torch_npu,'npu_quant_matmul',wrapped)

def install(ev,pins,model,cfg,mode,live):
    if mode in (20,37):return input20(ev,pins,model,live)
    from vllm_ascend.attention import dsa_v41 as ds
    assert hashlib.sha256(Path(ds.__file__).read_bytes()).hexdigest()==SOURCE
    assert mode in (14,40,41) and cfg.compress_ratios[0]==0
    site,=[n for n,m in model.named_modules() if n.endswith('.layers.0.self_attn')]
    attn=model.get_submodule(site)
    target=attn.dsa_attn.swa_cache_layer.kv_cache[0]
    ev.update(site=site+'.swa_cache_layer',shape=list(target.shape),stride=list(target.stride()),
              dtype=str(target.dtype),scatter_calls=0,mla_calls=0)
    state={}
    def scope(base,*a,**kw):
        assert not state.get('active')
        state['active']=True
        try:return base(*a,**kw)
        finally:state['active']=False
    pins.bind(attn,'forward',scope)
    def scatter(base,cache,indices,values):
        result=base(cache,indices,values)
        if not state.get('active') or cache.data_ptr()!=target.data_ptr():return result
        ev['scatter_calls']+=1
        ev['indices_shape']=list(indices.shape)
        ev['value_shape']=list(values.shape)
        if ev['scatter_calls']!=1:return result
        try:
            assert cache.ndim==4 and tuple(cache.shape[2:])==(1,512) and cache.dtype==torch.bfloat16
            assert values.shape==(64,512) and values.dtype==cache.dtype
            page=coordinates(indices[:64].cpu().tolist(),64,cache.shape[1])
            assert page<cache.shape[0]
            src=cache[page,:64,0]
            assert torch.equal(src,values)
            state.update(values=values.detach().clone(),page=page)
            ev.update(before=digest(src),page=page)
        except AssertionError:ev['gap']='SWA_SLOT_OR_SHAPE'
        return result
    def consume(base,q,*args,**kw):
        cache=kw.get('ori_kv')
        if not state.get('active') or cache is None or cache.data_ptr()!=target.data_ptr():return base(q,*args,**kw)
        ev['mla_calls']+=1
        if 'values' not in state or ev['calls']:return base(q,*args,**kw)
        page=state['page']
        original=state['values']
        try:
            assert kw['cmp_ratio']==0 and kw['layout_kv']=='PA_BBND'
            assert kw['cu_seqlens_q'].cpu().tolist()==[0,64] and kw['seqused_ori_kv'].cpu().tolist()==[64]
            assert kw['ori_block_table'][0,0].item()==page and 0<=page<cache.shape[0]
            assert cache.shape==target.shape and cache.stride()==target.stride()
            assert torch.equal(original,cache[page,:64,0])
            update=modify(original,mode)
            delta=int((update!=original).sum().item())
            assert delta>0
            # Only one populated page. Keep the exact PA layout, address map and tensor strides.
            # Never copy other requests. Retain physical page p and only its addressing prefix.
            assert page>0 and list(cache.shape[1:])==[128,1,512]
            shape=(page+1,*cache.shape[1:])
            words=1+sum((n-1)*s for n,s in zip(shape,cache.stride()))
            assert words*cache.element_size()<=512*1024*1024
        except AssertionError:
            import traceback
            ev['gap']=traceback.extract_tb(__import__('sys').exc_info()[2])[-1].line
            return base(q,*args,**kw)
        ev.update(calls=1,oracle=digest(update),bytes=words*cache.element_size())
        used=cache
        if live:
            used=torch.empty_strided(shape,cache.stride(),dtype=cache.dtype,device=cache.device)
            assert used.data_ptr()!=cache.data_ptr()
            used.zero_()
            used[page,:64,0].copy_(original)
            if mode==40:
                used[page,63,0].copy_(original[62])
                used[page,62,0].copy_(original[63])
            else:used[page,:64,0].copy_(update)
            ev.update(writes=1,changed=delta)
            kw['ori_kv']=used
        ev.update(used=digest(used[page,:64,0]),logical=[0,63],positions=[62,63] if mode==40 else [0,63])
        assert ev['used']==(ev['oracle'] if live else ev['before'])
        out=base(q,*args,**kw)
        assert digest(cache[page,:64,0])==ev['before']
        ev.update(preserved=True,output=digest(out[0]),reads=1)
        ev['consumers'].append('npu_sparse_flash_mla')
        return out
    pins.bind(ds,'scatter_cache_sk',scatter)
    pins.bind(torch.ops._C_ascend,'npu_sparse_flash_mla',consume)
