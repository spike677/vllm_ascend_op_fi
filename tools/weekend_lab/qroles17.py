"""One representative per Qwen4 role. Scope: isolated eager, one sequence, fixed TP2."""
import torch
from routing_probe import digest
from more_probe import same,get_tp_group
from fault_injection.b3.primitives import mantissa
from fault_injection.b3.storage import DenseRegionSnapshot
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes

def shifted(prepared,positions,mode):
    assert mode in (6,22)
    assert tuple(prepared.shape[:-1])==tuple(positions.shape)
    n=positions.shape[-1]
    assert n>1
    if mode==6:
        assert n>4097 and torch.equal(positions[...,4095:4098],torch.arange(4095,4098,device=positions.device,dtype=positions.dtype).expand_as(positions[...,4095:4098]))
        result=prepared.clone()
        result[...,4096:,:]=prepared[...,:n-4096,:]
        assert torch.equal(result[...,4095,:],prepared[...,4095,:])
    else:
        result=prepared.clone()
        result[...,1:,:]=prepared[...,:-1,:]
    return result

def limited_head(x,w):
    assert x.shape==(1,2048) and w.ndim==2 and w.shape[1]==2048
    assert w.dtype==x.dtype==torch.bfloat16
    return x[:,:32].contiguous() @ w[:,:32].contiguous().T

def role(model,base,mode):
    layer=base.rsplit('.self_attn.',1)[0]
    if mode in (12,19,39):return 'language_model.lm_head'
    if mode==3:return layer+'.mlp.shared_expert.act_fn'
    if mode in (18,30):return layer+'.self_attn.q_norm'
    if mode in (22,6):return layer+'.self_attn.rotary_emb'
    raise ValueError('ROLE_UNKNOWN')

def install(model,ev,pins,snaps,mode,live,token):
    m=model.get_submodule(ev['site'])
    def change(x,y):
        if not live:return x
        delta=int((x!=y).sum().item())
        if delta:
            ev['changed']+=delta
            ev['writes']+=1
        return y
    def hit(y,**kw):
        ev['reads']+=1
        ev['steps'].append(dict(output=digest(y[-1]),**kw))
    if mode==3:
        assert type(m).__name__=='AscendSiluAndMul'
        def gate(base,x,*a,**kw):
            if x.dtype!=torch.bfloat16 or x.shape[-1]!=512:return base(x,*a,**kw)
            ev['calls']+=1
            u,v=x.chunk(2,dim=-1)
            altered=change(x,torch.cat([mantissa(u,0),v],-1))
            y=base(altered,*a,**kw)
            if y.shape[-1]==v.shape[-1]:hit(y,input=digest(altered[-1]))
            return y
        pins.bind(m,'forward',gate)
    elif mode in (6,22):
        assert type(m).__name__=='_Qwen4ExpPreparedRotaryEmbedding'
        def rotate(base,positions,query,key,*a,**kw):
            n=positions.shape[-1]
            if n<2 or (mode==6 and n<=4097):return base(positions,query,key,*a,**kw)
            cached=m._prepared_cos_sin
            ev['calls']+=1
            if cached is None or tuple(cached.shape[:-1])!=tuple(positions.shape):return base(positions,query,key,*a,**kw)
            old=digest(cached)
            mapped=change(cached,shifted(cached,positions,mode))
            try:
                m._prepared_cos_sin=mapped
                out=base(positions,query,key,*a,**kw)
                idx=[4095,4096,4097] if mode==6 else [n-1]
                hit(out[0],length=n,rows=idx,source=[t if t<4096 else t-4096 for t in idx] if mode==6 else [n-2],
                    table=[digest(mapped[...,i,:]) for i in idx],before=[digest(cached[...,i,:]) for i in idx],
                    input=old)
                return out
            finally:
                m._prepared_cos_sin=cached
                assert digest(cached)==old
        pins.bind(m,'_forward_prepared',rotate)
    elif mode in (18,30):
        assert type(m).__name__=='AscendGemmaRMSNorm'
        rot=model.get_submodule(ev['site'].rsplit('.',1)[0]+'.rotary_emb')
        cache={}
        def norm(base,x,*a,**kw):
            y=base(x,*a,**kw)
            if not isinstance(y,torch.Tensor) or y.shape!=x.shape:return y
            ev['calls']+=1
            if mode==18:new=y*256
            else:
                z=x.float()
                v=z.square().mean(dim=-1,keepdim=True)
                eps=m.variance_epsilon
                new=(z*torch.rsqrt(v*64+eps)*(1+m.weight.float())).to(y.dtype)
            cache['y']=change(y,new)
            return cache['y']
        def reader(base,positions,query,key=None,*a,**kw):
            y=cache.pop('y',None)
            match=y is not None and y.data_ptr()==query.data_ptr() and y.numel()==query.numel()
            out=base(positions,query,key,*a,**kw)
            if match:hit(out[0],reader='rotary_emb')
            return out
        pins.bind(m,'forward',norm)
        pins.bind(rot,'forward',reader)
    elif mode in (12,19,39):
        w=m.weight
        assert w.dtype==torch.bfloat16 and w.is_contiguous() and not w.requires_grad
        shard=m.shard_indices
        a,b=int(shard.org_vocab_start_index),int(shard.org_vocab_end_index)
        ev.update(vocab=[a,b],token=token)
        if mode==12:
            if not a<=token<b:
                ev['non_owner']=True
                return
            from qkv17 import unique_parameter
            unique_parameter(model,w)
            t=w[token-a:token-a+1]
            if live:
                snaps.append(DenseRegionSnapshot(t,1<<20))
                t.copy_(change(t,torch.zeros_like(t)))
                assert torch.count_nonzero(t).item()==0
        class Matrix(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kw=kwargs or {}
                y=func(*args,**kw)
                if func._schema.name not in ('aten::mm','aten::linear') or len(args)<2:return y
                x,operand=args[:2]
                view=w.T if func._schema.name=='aten::mm' else w
                if not same(operand,view) or x.shape!=(1,w.shape[1]) or y.shape!=(1,w.shape[0]):return y
                with _disable_current_modes():
                    ev['calls']+=1
                    if mode==12:
                        if live:assert y[0,token-a].item()==0
                        hit(y,logit=float(y[0,token-a]))
                    else:
                        from fault_injection.b3.matmul import reverse_head_row
                        assert len(args)==2 or args[2] is None
                        alt=(limited_head(x,w) if mode==39 else reverse_head_row(x,w)) if live else y
                        cache['origin']=digest(y[-1])
                        result=change(y,alt)
                        cache['value']=result
                        return result
                return y
        cache={}
        def compute(base,*args,**kw):
            with Matrix():return base(*args,**kw)
        def gather(base,x,*args,**kw):
            observed=cache.pop('value',None)
            y=base(x,*args,**kw)
            if observed is not None and same(x,observed):
                hit(x,reader='tp.all_gather',original=cache.pop('origin'),contracted_k=32 if mode==39 and live else 2048)
            return y
        if mode in (19,39):pins.bind(get_tp_group(),'all_gather',gather)
        pins.bind(model,'compute_logits',compute)
