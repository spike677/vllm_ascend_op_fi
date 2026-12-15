"""Read-only, reversible evidence at a selected module or functional boundary."""
import torch
from routes18 import check

def sample(x):
    if isinstance(x,torch.Tensor):return dict(shape=list(x.shape),dtype=str(x.dtype))
    if isinstance(x,(list,tuple)):return [sample(i) for i in x[:3]]
    return type(x).__name__

class Trace:
    def __init__(self,runner,site,row,owner):
        self.seen=0
        self.example=None
        self.owner=owner
        base=runner.model
        if row==38:
            from vllm.distributed.parallel_state import get_tp_group
            self.wrap(get_tp_group(),'all_reduce')
        elif row==24:
            import vllm_ascend.sample.sampler as sampler
            self.wrap(sampler,'random_sample')
        elif row in (12,19):
            self.wrap(base if hasattr(base,'compute_logits') else base.language_model,'compute_logits')
        elif row in (14,40,41):
            self.wrap(base.get_submodule(site.rsplit('.swa_cache_layer',1)[0]),'forward')
        else:
            m=base.get_submodule(site)
            self.wrap(m,'forward')
    def wrap(self,obj,key):
        self.obj=obj
        self.key=key
        self.prior=vars(obj).get(key)
        self.defined=key in vars(obj)
        fn=getattr(obj,key)
        check(callable(fn),'SOURCE_MISSING')
        def action(*a,**kw):
            result=fn(*a,**kw)
            self.seen+=1
            if self.example is None:self.example=dict(inputs=sample(a),output=sample(result))
            return result
        self.pinned=action
        setattr(obj,key,action)
    def remove(self,owner):
        check(self.owner==owner and vars(self.obj).get(self.key) is self.pinned,'TRACE_OWNER')
        if self.defined:setattr(self.obj,self.key,self.prior)
        else:delattr(self.obj,self.key)
        check((self.key in vars(self.obj))==self.defined and vars(self.obj).get(self.key) is self.prior,'TRACE_RESTORE')
        return dict(seen=self.seen,example=self.example,removed=True,writes=0)
