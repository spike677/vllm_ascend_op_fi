"""Two distinct W8A8 shared-expert trials. Only the dummy lab may supply private test operands."""
import torch,torch_npu
from routing_probe import same,digest,clipped_codes

def wrap16(x,w,y):
    # INT16 modular reduction of integer products commutes with every grouping.
    # The sequential prefixes below are a reference order, not a claim about hardware.
    assert x.dtype==w.dtype==torch.int8 and y.dtype==torch.int32
    assert x.ndim==w.ndim==y.ndim==2 and x.size(1)==w.size(0) and y.shape==(x.size(0),w.size(1))
    assert x.size(1)*128*128 < (1<<31) and x.size(1)>1
    z=y.cpu().to(torch.int64)
    mod=((z+32768)%65536)-32768
    diff=(mod!=z).nonzero()
    if not len(diff):return y,None
    i,j=map(int,diff[0].tolist())
    # Reconstruct a complete dot product for the first differing output.
    terms=x[i].cpu().long()*w[:,j].cpu().long()
    sums=terms.cumsum(0)
    assert sums[-1]==z[i,j]
    k=int(((sums<-32768)|(sums>32767)).nonzero()[0,0])
    first=int(sums[k])
    old=int(sums[k-1]) if k else 0
    assert old+int(terms[k])==first and -32768<=old<=32767
    info=dict(row=i,column=j,k=k,prior=old,add=int(terms[k]),first=first,wrapped_first=(first+32768)%65536-32768,
              real=int(z[i,j]),expected=int(mod[i,j]),distinct=len(diff),width=16,contract_bits=32,
              k_total=len(terms),worst_case=len(terms)*128**2,order='reference_increasing_k')
    return mod.to(dtype=y.dtype,device=y.device),info

def select(model):
    c=[(n,m) for n,m in model.named_modules() if n.endswith('.mlp') and '.layers.' in n and
       getattr(m,'hash',None) is False and m.gate.tid2eid is None and m.shared_experts is not None]
    n,m=max(c,key=lambda kv:int(kv[0].split('.layers.')[1].split('.')[0]))
    g,d=m.shared_experts.gate_up_proj,m.shared_experts.down_proj
    assert g.weight.dtype==d.weight.dtype==torch.int8 and g.weight.ndim==d.weight.ndim==2
    assert g.weight.shape[1]==2*d.weight.shape[0] and d.weight.shape[1]==g.weight.shape[0]
    assert g.weight.numel()<=64*1024**2 and d.weight.numel()<=64*1024**2
    assert g.weight_scale_fp32.dtype==torch.float32
    return n+'.shared_experts',g,d

def nd(t):
    fmt=int(torch_npu.get_npu_format(t))
    assert fmt in (2,29)
    return t if fmt==2 else torch_npu.npu_format_cast(t,2)

def install(ev,pins,model,mode,live,fixture=None):
    assert mode in (3,39)
    site,g,d=select(model)
    def snapshot():return [digest(nd(t)) for t in (g.weight,d.weight)]+[digest(t) for t in (g.weight_scale_fp32,d.weight_scale)]
    if fixture is None:
        gate,down,gs,ds=g.weight,d.weight,g.weight_scale_fp32,d.weight_scale
    else:gate,down,gs,ds=fixture(g,d)
    w=nd(gate).cpu()
    ev.update(site=site,fixture=fixture is not None,gate_shape=list(gate.shape),
              weights=[digest(w),digest(nd(down)),digest(gs),digest(ds)],original=snapshot(),
              gate_calls=0,down_calls=0,consumers=[])
    seen={}
    def qmm(base,*args,**kw):
        if len(args)>=3 and same(args[1],g.weight):
            ev['gate_calls']+=1
            if args[0].shape[0]!=64 or kw.get('output_dtype')!=torch.int32 or kw.get('bias') is not None:
                ev['gap']='GATE_ABI'
                return base(*args,**kw)
            y=base(args[0],gate,*args[2:],**kw)
            ev.update(x=digest(args[0]),gate_out=digest(y),gate_nonzero=int(torch.count_nonzero(y).item()))
            used=y
            if mode==39:
                try:alt,info=wrap16(args[0],w,y)
                except AssertionError:alt,info=y,None
                if not info:ev['gap']='NO_VERIFIED_NARROW_OVERFLOW'
                else:
                    ev.update(overflow=info,oracle=digest(alt),delta=info['distinct'])
                    if live:
                        used=alt
                        ev.update(writes=1,changed=info['distinct'])
            seen['gate']=used
            ev['sent']=digest(used)
            return used
        if len(args)>=3 and same(args[1],d.weight):
            ev['down_calls']+=1
            if 'codes' in seen and same(args[0],seen['codes']) and same(kw.get('pertoken_scale'),seen['scale']):
                ev.update(operand=digest(args[0]),operand_scale=digest(kw['pertoken_scale']))
                y=base(args[0],down,ds,*args[3:],**kw)
                ev.update(output=digest(y),finite=bool(torch.isfinite(y).all().item()),final=snapshot())
                ev['reads']+=1
                ev['consumers'].append('npu_quant_matmul')
                return y
        return base(*args,**kw)
    def fused(base,*args,**kw):
        if not same(kw.get('weight_scale'),g.weight_scale_fp32):return base(*args,**kw)
        if 'gate' not in seen or not same(kw.get('x'),seen['gate']):
            ev['gap']='GATE_JOIN'
            return base(*args,**kw)
        ev['calls']+=1
        ev.update(activation_scale=digest(kw['activation_scale']),gate_used=digest(kw['x']))
        q,s=base(*args,**dict(kw,weight_scale=gs))
        ev.update(before=digest(q),scale=digest(s),shape=list(q.shape),nz=int(torch.count_nonzero(q).item()))
        if q.ndim!=2 or q.dtype!=torch.int8 or s.numel()!=64 or not torch.isfinite(s).all().item():
            ev['gap']='OUT_ABI'
            return q,s
        use=q
        if mode==3:
            other=clipped_codes(q,s)
            delta=int((other!=q).sum().item())
            ev.update(oracle=digest(other),delta=delta)
            if live and delta:
                ev.update(writes=1,changed=delta)
                use=other
        ev['used']=digest(use)
        seen.update(codes=use,scale=s)
        return use,s
    pins.bind(torch_npu,'npu_quant_matmul',qmm)
    pins.bind(torch.ops._C_ascend,'npu_dequant_swiglu_quant',fused)
