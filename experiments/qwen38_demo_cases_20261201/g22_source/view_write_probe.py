"""Read-only ATen/custom-op view-write census; opaque schemas remain unproven."""
import weakref
import torch
from torch.utils._python_dispatch import TorchDispatchMode

def tensors(x):
    if isinstance(x,torch.Tensor):yield x
    elif isinstance(x,(tuple,list)):
        for value in x:yield from tensors(value)
    elif isinstance(x,dict):
        for value in x.values():yield from tensors(value)

def describe(t):
    import torch_npu
    return dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                format=torch_npu.get_npu_format(t),storage_ptr=t.untyped_storage().data_ptr(),
                offset=t.storage_offset(),numel=t.numel(),contiguous=t.is_contiguous())

class ViewWrites(TorchDispatchMode):
    def __init__(self,context):
        super().__init__();self.context=context;self.events=[];self.pending=[];self.opaque={};self.truncated=False
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=str(func);schema=func._schema
        write=[];read=[]
        for i,arg in enumerate(schema.arguments):
            value=args[i] if i<len(args) else kwargs.get(arg.name)
            target=write if arg.alias_info is not None and arg.alias_info.is_write else read
            target.extend(t for t in tensors(value) if t.device.type=='npu')
        if 'ascend' in name and not write:self.opaque[name]=self.opaque.get(name,0)+1
        for t in read:
            for event,owner in self.pending:
                base=owner()
                if base is None or 'consumer' in event:continue
                if t.untyped_storage()._cdata!=base.untyped_storage()._cdata:continue
                if not t.is_contiguous() or not event['view']['contiguous']:continue
                lo=max(t.storage_offset(),event['view']['offset'])
                hi=min(t.storage_offset()+t.numel(),event['view']['offset']+event['view']['numel'])
                if t.dtype==base.dtype and lo<hi:
                    event.update(consumer=name,consumer_view=describe(t),overlap_elements=[lo,hi])
        result=func(*args,**kwargs)
        for t in write:
            base=t._base
            if base is None or base is t:continue
            if len(self.events)>=4000:self.truncated=True;continue
            event={'writer':name,'view':describe(t),'base':describe(base),
                   'shared_storage':t.untyped_storage()._cdata==base.untyped_storage()._cdata,
                   'context':self.context()}
            self.events.append(event);self.pending.append((event,weakref.ref(base)))
        return result
