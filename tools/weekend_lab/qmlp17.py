"""One prefill boundary. Follow the returned contribution into the next layer's gated residual."""
import hashlib
from pathlib import Path
import torch
from routing_probe import digest,same

PARENT='language_model.model.layers.'
SITE=PARENT+'3.mlp'

def targets(model):
    from vllm_ascend.models.qwen4_exp import hc_fused
    assert hashlib.sha256(Path(hc_fused.__file__).read_bytes()).hexdigest()=='ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24'
    layer=model.get_submodule(PARENT+'3')
    nxt=model.get_submodule(PARENT+'4')
    assert not layer.use_hc_sequence_parallel and not nxt.use_hc_sequence_parallel
    assert layer.mlp is model.get_submodule(SITE)
    return layer.mlp,nxt.attn_hyper_connection

def install(model,ev,pins,live):
    mlp,hc=targets(model)
    cache={}
    def write(base,*a,**kw):
        y=base(*a,**kw)
        if ev['calls'] or not isinstance(y,torch.Tensor) or tuple(y.shape)!=(127,2048):return y
        ev['calls']+=1
        before=digest(y)
        if y.dtype!=torch.bfloat16 or not torch.isfinite(y).all().item():
            ev['gap']='INVALID_CONTRIBUTION'
            return y
        count=int(torch.count_nonzero(y).item())
        if count<=0:
            ev['gap']='NO_EFFECT'
            return y
        used=torch.zeros_like(y) if live else y
        step=dict(before=before,used=digest(used),nonzero=count,shape=list(y.shape))
        ev['steps'].append(step)
        if live:ev.update(writes=1,changed=count)
        cache.update(used=used,original=y)
        return used
    def reader(key):
        def read(base,x,prev,inj):
            if 'used' not in cache or not same(prev,cache['used']):return base(x,prev,inj)
            raw=cache.pop('original')
            cache.clear()
            step=ev['steps'][0]
            step.update(reader=PARENT+'4.attn_hyper_connection.'+key,seen=digest(prev),
                        received_nz=int(torch.count_nonzero(prev).item()),residual=digest(x))
            y=base(x,prev,inj)
            step.update(result=digest(y[0] if isinstance(y,tuple) else y),restored=digest(raw))
            if step['seen']==step['used'] and step['before']==step['restored']:
                ev['reads']+=1
            return y
        return read
    pins.bind(mlp,'forward',write)
    for key in ('combine_and_mix','combine'):pins.bind(hc,key,reader(key))
