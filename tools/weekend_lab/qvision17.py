"""Real patch Conv3d operands. Keep persistent tensors and their identities intact."""
import hashlib
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

SITE='visual.patch_embed.proj'

def digest(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def inspect(model):
    m=model.get_submodule(SITE)
    fn=m._forward_method
    assert fn.__self__ is m and fn.__func__ is type(m).forward_oot
    assert type(m).__name__=='AscendConv3dLayer' and not m.training
    assert m.weight.shape==(1152,3,2,16,16) and m.bias.shape==(1152,)
    assert tuple(m.stride)==(2,16,16) and m.groups==1
    return m

def operands(mode,x,w,b):
    assert x.ndim==5 and x.shape[1:]==(3,2,16,16)
    assert w.shape[1:]==x.shape[1:] and b.shape==(w.shape[0],)
    if mode==17:return F.pad(x,(15,0,15,0,0,0)),w,b
    if mode==32:
        # Rounding on CPU makes the input-only cast independent of NPU FP8 support.
        low=x.detach().float().cpu().to(torch.float8_e4m3fn).float()
        assert torch.isfinite(low).all().item()
        return low.to(x),w,b
    assert mode==16
    from fault_injection.b3.primitives import mantissa
    return tuple(mantissa(t.half(),0) for t in (x,w,b))

class AddReader(TorchDispatchMode):
    def __init__(self,cache,ev):
        super().__init__()
        self.cache=cache
        self.ev=ev
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        ref=self.cache.get('patch')
        if ref is not None and func is torch.ops.aten.add.Tensor:
            for x in args[:2]:
                if isinstance(x,torch.Tensor) and x.data_ptr()==ref.data_ptr() and x.numel()==ref.numel():
                    step=self.ev['steps'][-1]
                    assert digest(x)==step['output']
                    step['reader']='aten.add.Tensor'
                    step['sum']=digest(out)
                    self.ev['reads']+=1
                    del self.cache['patch']
                    break
        return out

def install(model,ev,pins,mode,live):
    m=inspect(model)
    cache={}
    def visual(base,*a,**kw):
        with AddReader(cache,ev):return base(*a,**kw)
    def conv(base,x,weight,bias=None,*args,**kw):
        if weight is not m.weight:return base(x,weight,bias,*args,**kw)
        assert bias is m.bias and not args
        assert tuple(kw['stride'])==(2,16,16) and kw['groups']==1
        assert tuple(kw['padding'])==(0,0,0) and tuple(kw['dilation'])==(1,1,1)
        original=x,weight,bias
        before=[digest(t) for t in original]
        call=operands(mode,*original) if live else original
        used=[digest(t) for t in call]
        raw=base(*call,**kw)
        out=raw.to(x.dtype)
        assert out.shape==(x.shape[0],1152,1,1,1)
        assert before==[digest(t) for t in original]
        ev['calls']+=1
        ev['steps'].append(dict(before=before,used=used,original_preserved=True,
            incoming=list(x.shape),actual=list(call[0].shape),dtype=str(raw.dtype),
            output=digest(out),shape=list(out.shape)))
        if used!=before:
            ev['changed']+=sum(a!=b for a,b in zip(before,used))
            ev['writes']+=1
        cache['patch']=out
        return out
    pins.bind(model.visual,'forward',visual)
    pins.bind(F,'conv3d',conv)
