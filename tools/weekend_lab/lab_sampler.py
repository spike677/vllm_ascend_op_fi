"""Observe the new-image sampler's completed categorical read, never count transport."""
import functools,inspect,json,hashlib,sys
from pathlib import Path
FILES={'vllm_ascend/ops/triton/sample/categorical_sample.py':'bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a',
       'vllm_ascend/worker/v2/sample/gumbel.py':'921d5deb38b32240a2efcbaca3a701f1a8b9e9c70f3bc8fbfaa0179c0f8fef6b',
       'vllm/v1/worker/gpu/sample/gumbel.py':'820184641a0e4ea48bd837d66724a85f1f6fc2edc3bc1354577e2d635c0a68f1'}
def install(r):
    from torch.utils._python_dispatch import _disable_current_modes
    from fault_injection.b3.consumer_aliases import consumed
    from fault_injection.b3.runtime import pointer
    sampler=r.runner.sampler
    mod=sys.modules[type(sampler)._sample_random.__module__]
    assert type(sampler)._sample_random.__globals__ is vars(mod)
    fn=mod.gumbel_sample
    src=Path(inspect.getsourcefile(fn))
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    validated=any(src.as_posix().endswith('/'+path) and digest==h for path,h in FILES.items())
    log=Path('/evidence/sampler-%d.jsonl'%r.rank)
    def emit(**event):
        with log.open('a') as f:f.write(json.dumps(event)+'\n')
    emit(consumer=fn.__module__+'.'+fn.__qualname__,source=str(src),sha=digest,source_ok=validated)
    @functools.wraps(fn)
    def read(x,*a,**kw):
        if r.owner is None or r.recipe['kind']!='logits':return fn(x,*a,**kw)
        p=pointer(x);pending=r.pending.get(p)
        match=False
        if pending:
            t=pending[1]
            match=(t.ndim==x.ndim==2 and x.shape[0]==len(r.request_ids) and x.shape[1]==t.shape[1]
                and t.shape[0]>=x.shape[0] and x.data_ptr()==t.data_ptr() and x.stride()==t.stride() and t.dtype==x.dtype)
        out=fn(x,*a,**kw)
        with _disable_current_modes():
            complete=out.ndim==1 and out.numel()==x.shape[0] and not kw.get('is_drafting',False)
            joined=validated and match and complete and consumed(r,p,fn.__module__+'.'+fn.__qualname__)
            emit(owner=r.owner,recipe=r.recipe['name'],request_ids=list(r.request_ids),shape=list(x.shape),
                 input_ptr=p,pending=list(r.pending),matched=match,joined=joined,sampled=out.detach().cpu().tolist())
        return out
    mod.gumbel_sample=read
