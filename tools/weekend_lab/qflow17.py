"""Single-request experimental reader joins, bound to the Qwen4 candidate."""
from pathlib import Path
import inspect,hashlib
import torch
from routing_probe import digest,router_noise
from fault_injection.b3.q4_router import SITE,methods,SOURCES,stamp

def router(obj,ev,pins,live):
    functions=methods(obj)
    for (o,name),(suffix,h) in zip(functions,SOURCES.items(),strict=True):
        fn=getattr(o,name)
        f=Path(inspect.getsourcefile(fn))
        assert f.as_posix().endswith('/vllm_ascend/'+suffix)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    cache={}
    def score(base,*a,**kw):
        x=base(*a,**kw)
        if x.shape[0]<=1:return x
        assert not cache and x.shape[1]==256 and x.dtype==torch.float32
        ev['calls']+=1
        y=router_noise(x) if live else x
        assert torch.isfinite(y).all().item()
        delta=int((x!=y).sum().item())
        ev['writes']+=int(delta>0)
        ev['changed']+=delta
        cache.update(before=digest(x),scores=stamp(y))
        return y
    def select(base,*a,**kw):
        if not cache:return base(*a,**kw)
        assert cache['scores']==stamp(kw['router_logits'])
        w,ids=base(*a,**kw)
        assert list(ids.shape)==[kw['router_logits'].shape[0],8] and w.shape==ids.shape
        cache.update(ids=stamp(ids),weights=stamp(w),first=ids[0].tolist())
        return w,ids
    def dispatch(base,*a,**kw):
        if not cache:return base(*a,**kw)
        assert kw['layer'] is obj.routed_experts
        assert cache['ids']==stamp(kw['topk_ids']) and cache['weights']==stamp(kw['topk_weights'])
        y=base(*a,**kw)
        assert list(y.routed_out.shape)==[kw['topk_ids'].shape[0],2048]
        ev['reads']+=1
        ev['steps'].append(dict(input=cache['before'],modified=cache['scores']['sha'],output=digest(y.routed_out),
            ids=cache['ids']['sha'],weights=cache['weights']['sha'],first=cache['first'],reader='AscendFusedMoEMethod.apply'))
        cache.clear()
        return y
    for (o,name),hook in zip(functions,[score,select,dispatch],strict=True):pins.bind(o,name,hook)
