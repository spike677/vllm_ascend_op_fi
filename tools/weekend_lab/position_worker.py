"""One-site TP2 experiments. No production registration. All pins belong to this trial."""
import torch,os,traceback
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes
from discover_worker import Discovery,inspect_env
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
            if args[1].data_ptr()==w.data_ptr() and args[0].shape[-1]==w.shape[1]:
                with _disable_current_modes():
                    result=out.clone()
                    result[-1:]=reverse_head_row(args[0],w)
                    s.track(out,result)
                    return result
        if s.pending is not None:
            # Only completed numerical consumers. A view, a pointer alias, or merely
            # entering the next Python module is not a read.
            if any(k in op.lower() for k in ('norm','matmul','::mm','::bmm','::mul','::add','::linear',
                   '::div','::sub','::pow','::silu','::gelu','quant','gather','::exp','::sum','::mean','einsum')):
                for t in leaves((args,kwargs)):
                    if t.device==s.pending.device and t.numel() and t.data_ptr()==s.pending.data_ptr():
                        s.read(op)
                        break
        return out

class Step:
    def __init__(self,runner,g):
        self.r=runner
        self.geometry=g
        self.pins=[]
        self.handles=[]
        self.pending=self.head=self.original=None
        self.result=dict(writes=0,reads=0,changed=0,failed=0,consumers=[],restored=False)
    def read(self,op):
        if self.pending is not None:
            self.result['reads']+=1
            self.result['consumers'].append(op)
            self.pending=None
    def track(self,x,y):
        if self.pending is not None:self.result['failed']+=1
        self.result['changed']+=delta(x,y)
        self.result['writes']+=1
        self.pending=y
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
            match=self.pending is not None and x.data_ptr()==self.pending.data_ptr() and x.shape==self.pending.shape
            y=fn(*a,**kw)
            if match:self.read(fn.__name__)
            return y
        return wrapped
    def arm(self,n,k):
        from fault_injection.b3.vision import quant2
        model=self.r.model
        self.result.update(name=n,site=k)
        if k=='@logits':
            def wrapper(fn):
                def write(*a,**kw):
                    x=fn(*a,**kw)
                    return self.track(x,logits_transform(x,RECIPES[n],site='model.compute_logits',
                                      valid_columns=129280,call_index=self.result['writes']))
                return write
            self.pin(self.r,'_sample',self.consumer)
            self.pin(model,'compute_logits',wrapper)
        elif k=='@tp.all_reduce':
            g=get_tp_group()
            def wrapper(fn):
                def write(input_):
                    return fn(self.track(input_,quant2(input_,1)))
                return write
            self.pin(g.device_communicator,'all_reduce',self.consumer)
            self.pin(g,'all_reduce',wrapper)
        elif n.startswith('b3.row19.'):
            self.head=model.get_submodule(k.rsplit('.',1)[0])
            self.pin(get_tp_group(),'all_gather',self.consumer)
            self.pin(model,'compute_logits',self.watch)
        elif n.startswith(('generic.weight.','b3.row12.')):
            m=model.get_submodule(k.rsplit('.',1)[0])
            w=m.weight
            if n.startswith('b3.row12.'):
                a,b=self.geometry['vocab']
                if not (a<=10 and 12<b):
                    assert 12<a or b<=10
                    self.result['non_owner']=True
                    return
                w=w[10-a:13-a]
                y=torch.zeros_like(w)
            else:
                recipe=RECIPES[n] if w.dtype==torch.int8 else RECIPES[n.replace('.weight.','.activation.')]
                y=transform(w.detach(),recipe,site=k)
            self.original=w,w.clone(),w.data_ptr(),m,m.weight
            self.track(self.original[1],y)
            w.copy_(y)
            assert delta(w,y)==0
            self.pending=w
            self.pin(model,'compute_logits' if k.endswith('lm_head.weight') else 'forward',self.watch)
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
        torch.npu.synchronize()
        self.result['restored']=True
        return self.result

class Experiment(Discovery):
    @torch.inference_mode()
    def position14(self,action,n,k):
        row=dict(rank=int(self.rank),pid=os.getpid())
        try:
            family,g=inspect_env(self)
            if action=='arm':
                assert not hasattr(self,'_position14')
                current=self._position14=Step(self.model_runner,g)
                current.arm(n,k)
            else:
                assert action=='close'
                s=self._position14
                assert s.result['name']==n and s.result['site']==k and s.geometry==g
                row.update(s.close())
                del self._position14
        except Exception:row['error']=traceback.format_exc()[-1200:]
        return row
