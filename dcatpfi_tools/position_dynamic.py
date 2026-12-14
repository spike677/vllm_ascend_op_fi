"""One dynamic W8A8 projection, on explicitly selected calls only."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes
from fault_injection.b3.quant import same,substitute
from fault_injection.b3.primitives import activation_quant
from fault_injection.b3.catalogue import LIBRARY

class Dynamic(TorchDispatchMode):
    def __init__(self,step,kind):
        super().__init__()
        self.s,self.kind=step,kind
        self.pair=None
        self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kw=kwargs or {}
        op=func._schema.name.split('::')[-1]
        vals=dict(zip((x.name for x in func._schema.arguments),args))
        vals.update(kw)
        h=self.kind
        if op=='npu_dynamic_quant':
            x=vals.get('input',args[0] if args else None)
            if not isinstance(x,torch.Tensor) or x.ndim!=2 or vals.get('smooth_scales') is not None or vals.get('group_index') is not None:
                self.s.result['failed']+=1
                return func(*args,**kw)
            with _disable_current_modes():
                if h=='input_gain':
                    y=self.s.track(x,x/256)
                    args,kw=substitute(func,args,kw,{func._schema.arguments[0].name:y})
            out=func(*args,**kw)
            if h=='input_gain':self.s.observe(func,args,kw,out)
            q,scale=out
            if q.dtype!=torch.int8 or scale.numel()!=x.shape[0]:return out
            with _disable_current_modes():
                if h in ('saturation','requant','floor'):
                    b,p=activation_quant(x,scale,h)
                    self.s.track(q,b)
                    q,scale=b,p
            self.pair=(q,scale)
            return self.pair
        if op=='npu_quant_matmul':
            if self.pair is None or not same(vals.get('x1'),self.pair[0]) or not same(vals.get('pertoken_scale'),self.pair[1]):
                self.s.result['failed']+=1
                return func(*args,**kw)
            self.calls+=1
            ps=self.pair[1]
            with _disable_current_modes():
                if h in ('scale_over','scale_transfer'):
                    new=self.s.track(ps,ps*64 if h=='scale_over' else ps/256)
                    args,kw=substitute(func,args,kw,dict(pertoken_scale=new))
            out=func(*args,**kw)
            if h=='requant_output':
                with _disable_current_modes():
                    scale=ps.float().reshape(-1,1)/256
                    safe=torch.where(scale==0,torch.ones_like(scale),scale)
                    return self.s.track(out,(torch.round(out.float()/safe).clamp(-128,127)*scale).to(out.dtype))
            self.s.observe(func,args,kw,out)
            return out
        out=func(*args,**kw)
        self.s.observe(func,args,kw,out)
        return out

def install(step,n,k):
    layer=step.r.model.get_submodule(k)
    handler=LIBRARY[n]['handler']
    if handler=='batch':raise ValueError('MULTI_SEQUENCE_REQUIRED')
    if layer.weight.dtype!=torch.int8:raise ValueError('DYNAMIC_WEIGHT_REQUIRED')
    def wrap(fn):
        def invoke(*args,**kw):
            with Dynamic(step,handler) as mode:result=fn(*args,**kw)
            step.result.setdefault('projection_calls',[]).append(mode.calls)
            if mode.calls!=1:step.result['failed']+=1
            return result
        return invoke
    step.pin(step.r.model,'forward',step.watch)
    step.pin(layer,'forward',wrap)
    if handler=='requant_output' and k.endswith('.indexer.wq_b'):
        # V4.1 unflattens the result before rotating the tail in place.
        # Enter a local mode inside DSA. Only count a real operator reading
        # these bytes, never the wrapper, unflatten or argument handoff.
        indexer=step.r.model.get_submodule(k.rsplit('.',1)[0])
        step.pin(indexer,'apply_query_rope',step.watch)
        step.pin(indexer,'quantize_query',step.watch)
