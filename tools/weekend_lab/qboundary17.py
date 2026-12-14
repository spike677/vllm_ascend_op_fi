"""Observe Qwen4 GBSA decode, operator arguments and explicit matmuls without changing tensors."""
import hashlib,inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from fault_injection.b3.q4_qsa import seq
from qspec17 import inspect_site

def tensor(x):
    if not isinstance(x,torch.Tensor):return None
    return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype))

def install(model,ev,pins):
    from vllm_ascend.models.qwen4_exp import gbsa
    m=inspect_site(model)
    active=[]
    ev.update(ops={},abi=[],modules={},gbsa_sha256=hashlib.sha256(Path(gbsa.__file__).read_bytes()).hexdigest())
    def observe(base,*args,**kw):
        layer,q,kv,meta,out,req,pos,length=args
        if layer is not m:return base(*args,**kw)
        n=int(meta.num_actual_tokens)
        r=dict(n=n,k=tensor(kv[0]),v=tensor(kv[1]),q=tensor(q),
               out=tensor(out),pcp=getattr(meta,'pcp_context',None) is not None,
               planned=getattr(meta,'qsa_request_plan',None) is not None,dispatch=[])
        if n==1:
            used=int(seq(length[:1])[0])
            pages=(used+kv[0].shape[1]-1)//kv[0].shape[1]
            r.update(length=used,logical=seq(pos[:1]),request=seq(req[:1]),
                     slots=seq(meta.slot_mapping[:1]),pages=seq(meta.block_table[0,:pages]))
        active.append((r,out))
        try:y=base(*args,**kw)
        finally:active.pop()
        r['result_matches_out']=y.data_ptr()==out.data_ptr()
        ev['steps'].append(r)
        ev['calls']+=1
        return y
    def read(base,*args,**kw):
        y=base(*args,**kw)
        if active:
            r,out=active[-1]
            o=kw.get('out')
            def scalar(k):
                t=kw.get(k)
                return seq(t.reshape(-1)[:2]) if isinstance(t,torch.Tensor) else None
            r['dispatch'].append(dict(implementation=base.__module__+'.'+base.__qualname__,
                query=tensor(args[0]),sparse_indices=tensor(args[3]),count=tensor(args[4]),
                block_size=list(args[5]),layout=kw.get('layout_kv'),mask=kw.get('mask_mode'),
                used=scalar('seqused_kv'),cu_q=scalar('cu_seqlens_q'),
                table=tensor(kw.get('block_table')),metadata=tensor(kw.get('metadata')),
                explicit_out=o is not None,aliases=bool(o is not None and o.data_ptr()==out.data_ptr()),
                returned=tensor(y[0]),lse=tensor(y[1])))
            ev['reads']+=1
        return y
    class Ops(TorchDispatchMode):
        def __init__(self,site):
            super().__init__()
            self.site=site
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kw=kwargs or {}
            y=func(*args,**kw)
            name=func._schema.name
            if any(x in name.lower() for x in ('addmm','matmul','::mm','linear','gemm','attention','quant_mat','grouped_mm')):
                key=self.site+' '+name
                rec=ev['ops'].setdefault(key,dict(calls=0,examples=[]))
                rec['calls']+=1
                if len(rec['examples'])<8:
                    t=dict(inputs=[tensor(x) for x in args[:5]],output=tensor(y),kwargs=sorted(kw),
                        bias_tensor=tensor(kw.get('bias')),positional=len(args))
                    if t not in rec['examples']:rec['examples'].append(t)
            return y
    def watch(key):
        def f(base,*a,**kw):
            ev['modules'][key]=ev['modules'].get(key,0)+1
            with Ops(key):return base(*a,**kw)
        return f
    pins.bind(m.impl,'_dispatch_qsa',observe)
    pins.bind(gbsa,'generic_block_sparse_attention',read)
    pins.bind(model,'compute_logits',watch('lm_head'))
    pins.bind(m,'forward',watch('self_attn'))
    # Observe the live W8A8 projection's quantization boundary independently of model.forward.
    mdl=model.get_submodule(ev['site'])
    ev['bias']=tensor(getattr(mdl,'bias',None))
    pins.bind(mdl,'forward',watch('qkv_proj'))
