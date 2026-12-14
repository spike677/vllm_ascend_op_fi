"""Test redirection of the V4.1 projection output into private residual storage."""
import hashlib
from pathlib import Path
import torch
from routing_probe import digest

def private_view(residual,out):
    assert out.ndim==2 and out.shape[0]==64 and out.is_contiguous()
    assert residual.shape[0]==64 and residual.numel()>out.numel()
    assert residual.dtype==out.dtype==torch.bfloat16 and residual.device==out.device
    assert residual.is_contiguous() and residual.shape[-1]==out.shape[-1]
    assert residual.untyped_storage().data_ptr()!=out.untyped_storage().data_ptr()
    private=residual.clone()
    target=private.view(-1)[:out.numel()].view_as(out)
    assert target.data_ptr()==private.data_ptr()!=residual.data_ptr()
    return private,target

def install(ev,pins,model,cfg,mode,live):
    from vllm_ascend.models.deepseek_v41 import model as src
    assert hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest()=='3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1'
    assert mode==26
    name,=[k for k,m in model.named_modules() if k.endswith('.layers.0')]
    layer=model.get_submodule(name)
    label=layer.self_attn.v41_layer_name
    ev.update(site=name,producer=label,observed=[],reader_calls=0)
    state={}
    def pre(base,x,*args,**kw):
        if 'source' not in state:
            state['source']=x
            ev.update(residual_shape=list(x.shape),residual_dtype=str(x.dtype),before=digest(x))
        return base(x,*args,**kw)
    def write(base,x,out,key):
        if key!=label or ev['calls'] or 'source' not in state:return base(x,out,key)
        src=state['source']
        ev.update(calls=1,output_shape=list(out.shape),output_dtype=str(out.dtype))
        try:private,view=private_view(src,out)
        except AssertionError:
            ev.update(gap='DESTINATION_LAYOUT')
            return base(x,out,key)
        previous=view.clone()
        dst=view if live else out
        ret=base(x,dst,key)
        if live:
            # Mirror the completed projection, leaving only the residual diversion observable.
            out.copy_(view)
        state.update(output=out,reader=private if live else src)
        ev.update(writes=int(live),changed=int((dst!=previous).sum().item()) if live else 0,
                  redirected=dst.data_ptr()!=out.data_ptr(),source=digest(out),dest=digest(view),
                  prior=digest(previous),unchanged=digest(src)==ev['before'])
        return ret
    def post(base,x,residual,*args,**kw):
        if 'output' not in state or ev['reader_calls']:return base(x,residual,*args,**kw)
        ev['reader_calls']+=1
        ev['observed'].append([list(x.shape),list(residual.shape)])
        if x.data_ptr()!=state['output'].data_ptr() or residual.data_ptr()!=state['source'].data_ptr():
            ev.update(gap='SEQUENCE_OR_ADDRESS')
            return base(x,residual,*args,**kw)
        actual=state['reader']
        ev.update(reader=digest(actual),actual_x=digest(x))
        result=base(x,actual,*args,**kw)
        ev.update(reads=1,output=digest(result),preserved=ev['before']==digest(residual),
                  stable=digest(actual)==ev['reader'])
        ev['consumers'].append('npu_hc_post')
        return result
    pins.bind(layer,'hc_pre',pre)
    pins.bind(layer,'hc_post',post)
    getattr(torch.ops.vllm,'dsa_v41_forward')
    pins.bind(torch.ops.vllm,'dsa_v41_forward',write)
