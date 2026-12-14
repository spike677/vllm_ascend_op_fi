"""Read-only dispatch observation. Module calls and physical reads stay distinct."""
from torch.utils._python_dispatch import TorchDispatchMode
import torch
import weakref
from .address_ranges import intervals,overlap


def same_bytes(x,y):
    if (not isinstance(x,torch.Tensor) or x.dtype!=y.dtype or x.device!=y.device
            or x.numel()!=y.numel() or not x.numel() or x.data_ptr()!=y.data_ptr()):
        return False
    return overlap(x,y) is True and intervals(x)==intervals(y)


class Products(TorchDispatchMode):
    def __init__(self,model,events,describe,context=None):
        self.context=context if context is not None else {}
        self.scales={}
        super().__init__()
        self.events,self.describe=events,describe
        self.weights={}
        self.pending=[]
        self.shared=set()
        for name,m in model.named_modules():
            w=getattr(m,'weight',None)
            if isinstance(w,torch.Tensor) and w.ndim==2 and w.numel():
                self.weights.setdefault(w.data_ptr(),[]).append((name,w))
                scale=getattr(m,'weight_scale',None)
                if isinstance(scale,torch.Tensor):self.scales[name]=scale
        self.aliases=aliases(model)
        self.shared=set(self.aliases.values())
        self.stack=[]

    def enter(self,key):
        if key in self.shared and self.stack:
            parents=set(self.stack)
            options=[x for x in [key]+[k for k,v in self.aliases.items() if v==key]
                     if x.rpartition('.')[0] in parents]
            e=self.events.setdefault(key,dict(calls=0))
            if len(options)==1:
                attributed=e.setdefault('parent_calls',{})
                attributed[options[0]]=attributed.get(options[0],0)+1
            else:e['ambiguous_parent']=True
        self.stack.append(key)

    def leave(self,key):
        if self.stack and self.stack[-1]==key:self.stack.pop()

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        op=func._schema.name
        if op in ('aten::exponential_','aten::div_','aten::argmax','npu::npu_quant_matmul',
                  '_C_ascend::npu_sparse_attn_sharedkv','_C_ascend::npu_sparse_flash_mla'):
            count=self.context.setdefault('operators',{})
            count[op]=count.get(op,0)+1
        if self.stack and self.stack[-1] in self.shared:
            e=self.events.setdefault(self.stack[-1],dict(calls=0))
            ops=e.setdefault('inside_dispatch',[])
            if op not in ops and len(ops)<32:ops.append(op)
        if op in ('aten::add','aten::add_','aten::mul','aten::silu'):
            for t in args[:2]:self.consumed(t,op)
        if op in ('aten::_foreach_add','aten::_foreach_add_'):
            for group in args[:2]:
                if isinstance(group,(list,tuple)):
                    for t in group:self.consumed(t,op)
        if op in ('aten::mm','aten::linear','aten::addmm','vllm::unquantized_gemm','npu::npu_quant_matmul'):
            operands=args[1:3] if op=='aten::addmm' else args[:2]
            if len(operands)==2 and all(isinstance(v,torch.Tensor) for v in (*operands,out)):
                x,w=operands
                matches=[k for k,live in self.weights.get(w.data_ptr(),()) if same_bytes(w,live)]
                if len(matches)>1:
                    # Tied embeddings: one storage read, attribution needs independent evidence.
                    for key in matches:
                        self.events.setdefault(key,dict(calls=0))['ambiguous_weight']=matches
                elif matches:
                    key=matches[0]
                    e=self.events.setdefault(key,dict(calls=0))
                    e.setdefault('first',self.describe(out))
                    e['last']=self.describe(out)
                    if op=='npu::npu_quant_matmul' and key in self.scales:
                        scale=args[2] if len(args)>2 else (kwargs or {}).get('scale')
                        if same_bytes(scale,self.scales[key]):
                            e['scale_reads']=e.get('scale_reads',0)+1
                    e['dispatch_calls']=e.get('dispatch_calls',0)+1
                    e['calls']=max(e.get('forward_calls',0),e['dispatch_calls'])
                    e.setdefault('input',self.describe(x))
                    e.setdefault('operand',self.describe(w))
                    ops=e.setdefault('operator',[])
                    if op not in ops:ops.append(op)
                    # Do not hold a full model's activations in memory.
                    if len(self.pending)==4:self.pending.pop(0)
                    self.pending.append((weakref.ref(out),key))
        return out

    def score_input(self,module,x):
        if x is None:return
        for out,key in self.pending:
            if out() is not None and same_bytes(x,out()) and key.rpartition('.')[0]==module.rpartition('.')[0]:
                e=self.events[key]
                e['score_input_calls']=e.get('score_input_calls',0)+1

    def consumed(self,x,op):
        for index,(out,key) in enumerate(self.pending):
            if out() is not None and same_bytes(x,out()):
                e=self.events[key]
                readers=e.setdefault('consumer',[])
                if op not in readers:readers.append(op)
                e['consumer_calls']=e.get('consumer_calls',0)+1
                self.pending.pop(index)
                break


def aliases(model):
    names={}
    for key,m in model.named_modules(remove_duplicate=False):
        names.setdefault(id(m),[]).append(key)
    return {other:group[0] for group in names.values() for other in group[1:]}
