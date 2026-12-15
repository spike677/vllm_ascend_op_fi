"""Qwen4 decode. One GBSA explicit-out address, one exact private residual consumer."""
import torch
from routing_probe import digest
from qspec17 import inspect_site,SITE

def private(src,out):
    assert src.shape==(1,8192) and out.shape==(1,8,256)
    assert src.dtype==out.dtype==torch.bfloat16 and src.device==out.device
    assert src.is_contiguous() and out.is_contiguous()
    assert src.untyped_storage().data_ptr()!=out.untyped_storage().data_ptr()
    x=src.clone()
    dst=x[0,:out.numel()].view_as(out)
    assert dst.data_ptr()==x.data_ptr()!=src.data_ptr() and dst.stride()==out.stride()
    return x,dst

def install(model,ev,pins,live):
    from vllm_ascend.models.qwen4_exp import gbsa,hc_fused
    import hashlib
    from pathlib import Path
    assert hashlib.sha256(Path(hc_fused.__file__).read_bytes()).hexdigest()=='ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24'
    m=inspect_site(model)
    layer=model.get_submodule(SITE.rsplit('.',1)[0])
    assert not layer.use_hc_sequence_parallel and m is layer.self_attn
    state={}
    ev.update(steps=[],mix=[],gbsa=0)
    def mix(base,*a,**kw):
        y=base(*a,**kw)
        if y[0].shape[0]==1 and not ev['calls']:
            state['source']=y[0]
            ev['mix'].append([list(y[0].shape),str(y[0].dtype)])
        return y
    def active(base,*a,**kw):
        if a[0] is not m or ev['calls'] or int(a[3].num_actual_tokens)!=1:
            return base(*a,**kw)
        state['out']=a[4]
        try:return base(*a,**kw)
        finally:state.pop('out',None)
    def write(base,*a,**kw):
        if 'out' not in state or ev['calls']:return base(*a,**kw)
        ev['gbsa']+=1
        out=kw.get('out')
        src=state.get('source')
        if out is None or src is None or out.data_ptr()!=state['out'].data_ptr() or kw['seqused_kv'].tolist()!=[128]:
            ev['gap']='UNSUPPORTED_READ_OR_DESTINATION'
            return base(*a,**kw)
        try:copy,dst=private(src,out)
        except AssertionError:
            ev.update(gap='UNSUPPORTED_STORAGE',dst_shape=list(out.shape),dst_stride=list(out.stride()))
            return base(*a,**kw)
        ev['calls']+=1
        prev=dst.clone()
        s=dict(prior=digest(prev),before=digest(src),layout=kw['layout_kv'],length=128,
               dtype=str(out.dtype),shape=list(out.shape),redirected=live)
        ev['steps'].append(s)
        target=dst if live else out
        result=base(*a,**dict(kw,out=target))
        s['aliases']=result[0].data_ptr()==target.data_ptr()
        if live:
            out.copy_(dst)
            ev.update(writes=1,changed=int((prev!=dst).sum().item()))
        s.update(produced=digest(target),delivered=digest(out),private=digest(dst))
        state.update(actual=copy if live else src)
        return result
    def read(base,hidden_states,prev_block_output,prev_injection):
        if 'actual' not in state:return base(hidden_states,prev_block_output,prev_injection)
        x=state.pop('actual')
        s=ev['steps'][0]
        if hidden_states.data_ptr()!=state['source'].data_ptr() or s['before']!=digest(hidden_states):
            ev['gap']='READER_DISAGREEMENT'
            return base(hidden_states,prev_block_output,prev_injection)
        s.update(reader='mlp_hyper_connection.combine_and_mix',source=digest(prev_block_output),
                 seen=digest(x[0,:2048].view(1,8,256)),tail=torch.equal(x[:,2048:],hidden_states[:,2048:]))
        y=base(x,prev_block_output,prev_injection)
        s.update(result=digest(y[1]),restored=digest(hidden_states))
        ev['reads']+=1
        return y
    pins.bind(layer.attn_hyper_connection,'combine_and_mix',mix)
    pins.bind(layer.attn_hyper_connection,'mix',mix)
    pins.bind(m.impl,'_dispatch_qsa',active)
    pins.bind(gbsa,'generic_block_sparse_attention',write)
    pins.bind(layer.mlp_hyper_connection,'combine_and_mix',read)
