"""Single-position administrative experiments. No production registration. All pins belong to this trial."""
import torch,os,traceback
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes

from fault_injection.b3.generic import RECIPES,transform,logits_transform
from fault_injection.b3.matmul import reverse_head_row
from vllm.distributed.parallel_state import get_tp_group

def delta(x,y):
    return int((x.contiguous().view(torch.uint8)!=y.contiguous().view(torch.uint8)).sum().item())

def leaves(items):
    if isinstance(items,torch.Tensor):yield items
    elif isinstance(items,(tuple,list)):
        for item in items:yield from leaves(item)
    elif isinstance(items,dict):yield from leaves(tuple(items.values()))

class Reads(TorchDispatchMode):
    def __init__(self,session):
        super().__init__()
        self.s=session
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        s=self.s
        kwargs=kwargs or {}
        op=func._schema.name
        out=func(*args,**kwargs)
        if s.head is not None and op in ('aten::mm','aten::linear') and len(args)>=2:
            w=s.head.weight
            from position_products import same_bytes
            x,operand=args[:2]
            view=w.T if op=='aten::mm' else w
            if (same_bytes(operand,view) and operand.shape==view.shape and operand.stride()==view.stride()
                    and x.shape==(1,w.shape[1]) and x.dtype==w.dtype==out.dtype==torch.bfloat16
                    and out.shape==(1,w.shape[0]) and (len(args)==2 or args[2] is None)
                    and kwargs.get('bias') is None):
                with _disable_current_modes():
                    result=out.clone()
                    result[-1:]=reverse_head_row(args[0],w)
                    s.track(out,result)
                    return result
        s.observe(func,args,kwargs,out)
        return out

class Step:
    def __init__(self,runner,g):
        self.r=runner
        self.geometry=g
        self.pins=[]
        self.handles=[]
        self.active=self.pending=self.head=self.original=None
        self.result=dict(writes=0,reads=0,changed=0,failed=0,consumers=[],restored=False)
    def observe(self,func,args,kwargs,out):
        from address_ranges import overlap
        from fault_injection.b3.runtime import reads_numeric_values
        if self.active is None:return
        op=func._schema.name
        for t in leaves((args,kwargs)):
            matched=overlap(t,self.active)
            if matched is False:continue
            alias=any(a.alias_info is not None for a in func._schema.returns)
            numeric=bool(matched and not alias and reads_numeric_values(op) and
                         op not in ('aten::clone','aten::contiguous','aten::_to_copy','aten::to','aten::copy_'))
            self.result.setdefault('overlaps',[]).append(dict(op=op,write=self.result['writes'],
               shape=list(t.shape),stride=list(t.stride()),matched=matched,numeric=numeric,
               relative=t.data_ptr()-self.active.data_ptr()))
            if numeric:self.read(op)
            elif (matched and op in ('aten::to','aten::_to_copy','aten::clone','aten::contiguous')
                  and isinstance(out,torch.Tensor) and t.shape==self.active.shape==out.shape
                  and t.data_ptr()==self.active.data_ptr() and t.stride()==self.active.stride()
                  and out.data_ptr()!=t.data_ptr()):
                # Follow exact full copies, including the sampler's BF16->FP32 cast.
                # Transfer is not proof of consumption. Require a subsequent reader.
                self.active=out
                self.result['overlaps'][-1]['forwarded']=str(out.dtype)
    def read(self,op):
        if self.pending is not None:
            self.result['reads']+=1
            self.result['consumers'].append(op)
            self.pending=None
    def track(self,x,y):
        if self.pending is not None:self.result['failed']+=1
        self.result['changed']+=delta(x,y)
        self.result['writes']+=1
        self.active=self.pending=y
        return y
    def pin(self,obj,key,decorator):
        bound=getattr(obj,key)
        assert key not in vars(obj) and bound.__self__ is obj
        fn=decorator(bound)
        setattr(obj,key,fn)
        self.pins.append((obj,key,bound,fn))
    def watch(self,fn):
        def wrapped(*a,**kw):
            with Reads(self):return fn(*a,**kw)
        return wrapped
    def consumer(self,fn):
        def wrapped(*a,**kw):
            x=a[0] if a else next(iter(kw.values()))
            from position_products import same_bytes
            match=self.pending is not None and same_bytes(x,self.pending) and x.shape==self.pending.shape
            with Reads(self):y=fn(*a,**kw)
            if match:
                self.result.setdefault('boundary',[]).append(fn.__name__)
                if self.head is not None:self.read('tp.all_gather')
            return y
        return wrapped
    def arm(self,n,k):
        from fault_injection.b3.vision import quant2
        model=self.r.model
        self.result.update(name=n,site=k)
        from fault_injection.b3.catalogue import LIBRARY
        if LIBRARY.get(n,{}).get('scope')=='decoder.dynamic_quant_projection':
            from position_dynamic import install
            install(self,n,k)
        elif k=='@tp.all_reduce':
            g=get_tp_group()
            def wrapper(fn):
                def write(input_):
                    return fn(self.track(input_,quant2(input_,1)))
                return write
            self.pin(g.device_communicator,'all_reduce',self.consumer)
            self.pin(g,'all_reduce',wrapper)
        elif n.startswith('b3.row19.'):
            assert n=='b3.row19.accumulation_precision' and k.endswith('.weight')
            module=k.rsplit('.',1)[0]
            assert module in self.geometry['vocab_shards']
            self.head=model.get_submodule(module)
            assert self.head.weight.ndim==2 and self.head.weight.dtype==torch.bfloat16
            assert getattr(self.head,'bias',None) is None
            self.pin(get_tp_group(),'all_gather',self.consumer)
            self.pin(model,'compute_logits',self.watch)
        elif n.startswith(('generic.weight.','b3.row12.')):
            m=model.get_submodule(k.rsplit('.',1)[0])
            w=m.weight
            if n.startswith('b3.row12.'):
                a,b=self.geometry['vocab_shards'][k.rsplit('.',1)[0]]
                self.result['vocab_range']=[a,b]
                start,end=max(10,a),min(13,b)
                if start>=end:
                    self.result['non_owner']=True
                    return
                self.result['owned_tokens']=list(range(start,end))
                w=w[start-a:end-a]
                y=torch.zeros_like(w)
            else:
                recipe=RECIPES[n] if w.dtype==torch.int8 else RECIPES[n.replace('.weight.','.activation.')]
                y=transform(w.detach(),recipe,site=k)
            self.original=w,w.clone(),w.data_ptr(),m,m.weight
            self.track(self.original[1],y)
            w.copy_(y)
            assert delta(w,y)==0
            self.active=self.pending=w
            self.pin(model,'compute_logits' if k.endswith('lm_head.weight') else 'forward',self.watch)
            # The indexer and compressor run inside an opaque operator. Re-enter
            # dispatch locally so the proof includes their linear/matmul call.
            if k.endswith(('.compressor.wgate.weight','.indexer.weights_proj.weight')):
                self.pin(m,'forward',self.watch)
        else:
            site=model.get_submodule(k)
            self.pin(model,'forward',self.watch)
            def hook(module,inputs,out):
                with _disable_current_modes():
                    x=out[0] if type(out) is tuple else out
                    if n in RECIPES:
                        y=transform(x,RECIPES[n],site=k,call_index=self.result['writes'])
                    else:
                        gain={'b3.row18.norm_output':256,'b3.row30.norm_variance_over':0.125,
                              'b3.row30.norm_variance_under':8,'b3.row7.mlp_contribution_loss':0}[n]
                        y=x*gain if gain else torch.zeros_like(x)
                    self.track(x,y)
                    return (y,*out[1:]) if type(out) is tuple else y
            self.handles.append((site,site.register_forward_hook(hook)))
    def close(self):
        torch.npu.synchronize()
        if self.pending is not None:self.result['failed']+=1
        for m,h in self.handles:
            assert h.id in m._forward_hooks
            h.remove()
            assert h.id not in m._forward_hooks
        for obj,key,old,fn in reversed(self.pins):
            assert vars(obj).get(key) is fn
            delattr(obj,key)
            new=getattr(obj,key)
            assert new.__func__ is old.__func__ and new.__self__ is obj
        if self.original is not None:
            w,old,ptr,m,weight=self.original
            assert w.data_ptr()==ptr and m.weight is weight
            w.copy_(old)
            assert delta(old,w)==0
            import hashlib
            digest=lambda a:hashlib.sha256(a.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            self.result['restored_bytes']=[digest(old),digest(w)]
        torch.npu.synchronize()
        self.result['restored']=True
        return self.result

