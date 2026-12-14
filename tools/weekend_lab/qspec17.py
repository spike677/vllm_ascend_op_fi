"""Bounded view of the actual eager Qwen4 calculation and two separate trials."""
import hashlib,inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from fault_injection.b3.q4_qsa import SITE,SOURCE,seq,view,slots_for
from routing_probe import digest
from more_probe import same,get_tp_group

def replay(q,k,v):
    # First logical token of one causal prefill, one KV head, no prefix or sink.
    assert q.ndim==2 and k.shape==v.shape==(1,q.shape[1])
    score=q.float()@k.float().T*q.shape[1]**-.5
    mass=(score-score.max(-1,keepdim=True).values).exp()
    assert torch.isfinite(score).all().item() and torch.all(mass==1).item()
    numerator=mass@v.float()
    total=mass.sum(-1,keepdim=True)
    return (numerator/total).to(q),(numerator/(total+mass[:,:1])).to(q)

def inspect_site(model):
    from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
    m=model.get_submodule(SITE)
    assert not use_qsa_hotpath()
    assert hashlib.sha256(Path(inspect.getfile(type(m.impl))).read_bytes()).hexdigest()==SOURCE
    return m

def attention(model,ev,pins,live):
    m=inspect_site(model)
    cache={}
    ev['decode']=[]
    def op(base,*args,**kw):
        layer,q,kv,meta,out,req,pos,length=args
        result=base(*args,**kw)
        n=meta.num_actual_tokens
        if layer is not m:return result
        if n==1:
            ev['decode'].append(dict(logical=seq(pos[:1]),request=seq(req[:1]),length=seq(length[:1]),
                 block_table_shape=list(meta.block_table.shape),pages=seq(meta.block_table[0,:1]),
                 k_shape=list(kv[0].shape),stride=list(kv[0].stride()),dtype=str(kv[0].dtype)))
            return result
        if ev['calls']:return result
        ev['calls']+=1
        try:
            assert 1<n<=128 and seq(req[:n])==[0]*n and seq(pos[:n])==list(range(n))
            assert not getattr(meta,'pcp_context',None) and not getattr(meta,'pcp_full_graph',False)
            assert result.data_ptr()==out.data_ptr() and q[0].shape==result[0].shape
            slots=slots_for(list(range(n)),seq(meta.block_table[0,:1]),128)
            assert seq(meta.slot_mapping[:n])==slots
            assert len(kv)==2 and all(t.shape[1:]==(128,1,256) for t in kv)
            key,val=[view(t,slots[0]) for t in kv]
            normal,fault=replay(q[0],key,val)
            assert torch.equal(normal,result[0]) and not torch.equal(fault,normal)
            before=digest(result[0])
            record=dict(before=before,normal=digest(normal),replay=digest(fault),slot=slots[0],
                valid=[0],denominator=2 if live else 1,num_tokens=n,pcp=False)
            ev['steps'].append(record)
            if live:
                ev['changed']=int((fault!=normal).sum().item())
                ev['pending']=True
                result[0].copy_(fault)
                ev['writes']=1
                ev['pending']=False
            record['used']=digest(result[0])
            cache['out']=result
        except Exception as exc:
            if ev['writes'] or ev.get('pending'):raise
            ev['rejected']=str(exc) or type(exc).__name__
        return result
    class Read(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            out=func(*args,**(kwargs or {}))
            if 'out' in cache and func._schema.name=='aten::mul' and isinstance(args[0],torch.Tensor) and args[0].data_ptr()==cache['out'].data_ptr():
                step=ev['steps'][0]
                assert digest(args[0][0])==step['used']
                step.update(reader='aten::mul',output=digest(out[0]))
                ev['reads']+=1
                cache.clear()
            return out
    def watch(base,*a,**kw):
        if ev['calls']:return base(*a,**kw)
        with Read():return base(*a,**kw)
    pins.bind(m.impl,'_dispatch_qsa',op)
    pins.bind(m,'forward',watch)

def projection(model,ev,pins,live):
    # One finite projected vocabulary entry per rank. This is an output proxy.
    layer=model.get_submodule('language_model.lm_head')
    w=layer.weight
    cache={}
    class Matrix(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            y=func(*args,**(kwargs or {}))
            if ev['calls'] or func._schema.name not in ('aten::mm','aten::linear') or len(args)<2:return y
            x,operand=args[:2]
            expected=w.T if func._schema.name=='aten::mm' else w
            if not same(operand,expected) or x.shape!=(1,2048) or y.shape!=(1,w.shape[0]):return y
            assert torch.isfinite(y[0,0]).item()
            ev['calls']+=1
            # Conservative bound on all possible partial sums of this dot product.
            bound=float((x[0].cpu().double()*w[0].cpu().double()).abs().sum().item())
            s=dict(original=float(y[0,0]),fp_sum_bound=bound,k=x.shape[1],original_hash=digest(y))
            used=y
            if live:
                used=y.clone()
                used[0,0]=float('inf')
                ev.update(writes=1,changed=1)
            cache['x']=used
            s['used']=digest(used)
            ev['steps'].append(s)
            return used
    def compute(base,*args,**kw):
        if ev['calls']:return base(*args,**kw)
        with Matrix():return base(*args,**kw)
    def gather(base,x,*args,**kw):
        match='x' in cache and same(x,cache['x'])
        y=base(x,*args,**kw)
        if match:
            r=ev['steps'][0]
            assert digest(x)==r['used']
            offset=int(get_tp_group().rank_in_group)*x.shape[-1]
            entry=y.reshape(-1)[offset]
            assert bool(torch.isposinf(entry).item())==live
            r.update(reader='tp.all_gather',inf=live,output=digest(y))
            ev['reads']+=1
            cache.clear()
        return y
    pins.bind(get_tp_group(),'all_gather',gather)
    pins.bind(model,'compute_logits',compute)

def sampler_id(fn):
    impl=fn
    if type(fn).__name__=='KernelOverride':
        assert type(fn).__module__=='vllm.triton_utils.dispatcher'
        impl=fn._impl
        assert impl is fn.func
    path=Path(inspect.getfile(impl))
    return dict(module=impl.__module__,name=impl.__qualname__,wrapper=type(fn).__qualname__,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def inspect_calls(model,ev,pins):
    import vllm.v1.worker.gpu.sample.sampler as sampler
    ev.update(ops={},random_calls=[])
    fn=sampler.gumbel_sample
    ev['sampling_function']=sampler_id(fn)
    def record(base,*a,**kw):
        y=base(*a,**kw)
        ev['random_calls'].append(dict(shape=list(a[0].shape),result=digest(y),forward_index=ev['calls']))
        return y
    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            key=func._schema.name
            if any(t in key.lower() for t in ('addmm','matmul','add_mm','mm_add','mmadd','gbsa','sparse_attention','linear','aten::mm')):
                hist=ev['ops']
                hist[key]=hist.get(key,0)+1
            return func(*args,**(kwargs or {}))
    def forward(base,*a,**kw):
        ev['calls']+=1
        with Watch():out=base(*a,**kw)
        ev['reads']+=1
        return out
    pins.bind(sampler,'gumbel_sample',record)
    pins.bind(model,'forward',forward)
