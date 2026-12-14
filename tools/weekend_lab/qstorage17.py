"""Qwen4 isolated decode: make one real ND alias private, and check the following read."""
import hashlib,inspect
from pathlib import Path
import torch
from routing_probe import digest

def private_state(conv,slot):
    # Preserve the logical slot and dimensions. Only the proven slot is initialized.
    assert conv.ndim==3 and conv.shape[1:]==(3,4096) and 0<slot<len(conv)
    assert conv.dtype==torch.bfloat16 and conv.stride(0)>=12288 and conv[slot].is_contiguous()
    assert all(s>0 for s in conv.stride()) and conv.numel()*conv.element_size()<=32<<20
    assert conv.untyped_storage().nbytes()>conv.numel()*conv.element_size()
    temp=torch.empty(conv.shape,device=conv.device,dtype=conv.dtype)
    temp[slot].copy_(conv[slot])
    assert temp.untyped_storage().data_ptr()!=conv.untyped_storage().data_ptr()
    assert torch.equal(conv[slot],temp[slot])
    return temp

def detach(layer,ev,pins,live):
    import torch_npu
    from vllm_ascend.attention import gdn
    from vllm.forward_context import get_forward_context
    from fault_injection.b3.q4_state import SITE,index,GDN,views
    assert layer.prefix==SITE and type(layer)._forward_core is gdn.AscendGatedDeltaNetAttention._forward_core
    assert hashlib.sha256(Path(gdn.__file__).read_bytes()).hexdigest()==GDN
    assert 'causal_conv1d_update' in vars(gdn)
    state={}
    def core(base,*a,**kw):
        meta=get_forward_context().attn_metadata[layer.prefix]
        if meta.num_spec_decodes or meta.num_prefills+meta.num_decodes!=1:
            ev['rejected']='NOT_SINGLE'
            return base(*a,**kw)
        slot=index(meta.non_spec_state_indices_tensor)
        buf,other=views(layer,slot)
        if meta.num_prefills:
            result=base(*a,**kw)
            state.update(slot=slot,ready=digest(buf))
            return result
        if 'ready' not in state or 'rejected' in ev or ev['reads']:return base(*a,**kw)
        assert slot==state['slot']==index(meta.non_spec_decode_metadata.causal_conv1d.cache_indices)
        state['armed']=True
        try:return base(*a,**kw)
        finally:state['armed']=False
    def update(base,x,conv,*a,**kw):
        if not state.get('armed'):return base(x,conv,*a,**kw)
        slot=state['slot']
        assert index(kw['conv_state_indices'])==slot and conv is layer.kv_cache[0]
        assert torch_npu.get_npu_format(conv)==2 and conv[slot].data_ptr()==views(layer,slot)[0].data_ptr()
        prior=digest(conv[slot])
        if 'event' not in state:
            assert prior==state['ready']
            target=private_state(conv,slot) if live else conv
            result=base(x,target,*a,**kw)
            produced=digest(target[slot])
            stayed=digest(conv[slot])
            ev['calls']+=1
            state['event']=dict(slot=slot,ready=prior,writer=produced,owner_after_writer=stayed,
                stride=list(conv.stride()),storage=conv.untyped_storage().nbytes(),view_bytes=conv.numel()*conv.element_size())
            if live:
                assert stayed==prior
                diff=int((target[slot]!=conv[slot]).sum().item())
                ev['writes']+=int(diff!=0)
                ev['changed']+=diff
            return result
        step=state['event']
        assert step['owner_after_writer']==prior
        result=base(x,conv,*a,**kw)
        step.update(reader='causal_conv1d_update',input=prior,output=digest(result),next_state=digest(conv[slot]))
        assert step['next_state']!=prior
        ev['reads']+=1
        ev['steps'].append(step)
        return result
    pins.bind(layer,'_forward_core',core)
    pins.bind(gdn,'causal_conv1d_update',update)

def destination(layer,ev,pins,live):
    from vllm_ascend.models.qwen4_exp import hc_fused
    assert not layer.use_hc_sequence_parallel
    assert hashlib.sha256(Path(hc_fused.__file__).read_bytes()).hexdigest()=='ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24'
    bind_destination(layer,ev,pins,live)

def bind_destination(layer,ev,pins,live):
    store={}
    def output(base,*a,**kw):
        z=base(*a,**kw)
        if z.shape[0]>1:store['source']=z
        return z
    def consume(base,hidden_states,prev_block_output,prev_injection):
        attention=store.pop('source',None)
        if attention is None:return base(hidden_states,prev_block_output,prev_injection)
        if (prev_block_output is not attention or hidden_states.ndim!=2 or attention.ndim!=2
             or hidden_states.shape[0]!=attention.shape[0] or hidden_states.shape[1]<attention.shape[1]
             or hidden_states.dtype!=attention.dtype or hidden_states.data_ptr()==attention.data_ptr()):
            ev['rejected']='UNPROVEN_RESIDUAL_JOIN'
            return base(hidden_states,prev_block_output,prev_injection)
        ev['calls']+=1
        width=attention.shape[1]
        before=digest(hidden_states)
        target=hidden_states.clone() if live else hidden_states
        if live:
            diff=int((target[:,:width]!=attention).sum().item())
            ev['changed']+=diff
            ev['writes']+=int(diff!=0)
            target[:,:width].copy_(attention)
            assert torch.equal(target[:,:width],attention)
        assert torch.equal(target[:,width:],hidden_states[:,width:])
        step=dict(before=before,rows=len(target),width=width,total=target.shape[1],
                  source=digest(attention),destination=digest(target[:,:width]),reader='mlp_hyper_connection.combine_and_mix')
        result=base(target,prev_block_output,prev_injection)
        step['output']=digest(result[1])
        step['restored']=digest(hidden_states)
        assert step['restored']==before
        ev['reads']+=1
        ev['steps'].append(step)
        return result
    pins.bind(layer.self_attn,'forward',output)
    pins.bind(layer.mlp_hyper_connection,'combine_and_mix',consume)
