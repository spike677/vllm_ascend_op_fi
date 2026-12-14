"""One valid first-position key plus the real learned sink on uncompressed V4.1 SWA."""
from pathlib import Path
import hashlib
import torch
from routing_probe import digest

def replay(q,kv,sink,scale):
    assert q.ndim==2 and kv.shape==(1,q.shape[-1]) and sink.shape==(len(q),)
    assert q.dtype==kv.dtype==torch.bfloat16 and sink.dtype==torch.float32 and scale>0
    scores=(q.float()@kv.float().T)*scale
    denom=torch.cat([scores,sink[:,None]],dim=1)
    assert torch.isfinite(denom).all().item()
    masses=(denom-denom.amax(1,keepdim=True)).exp()
    normal=masses.sum(1,keepdim=True)
    repeat=normal+masses[:,:1]
    # Attention sums weighted values into a positive-zero accumulator.
    num=torch.zeros_like(q,dtype=torch.float32).addcmul(masses[:,:1],kv.float())
    return (num/normal).to(q),(num/repeat).to(q),masses

def install(ev,pins,model,cfg,mode,live):
    from vllm_ascend.attention import dsa_v41 as ds
    assert hashlib.sha256(Path(ds.__file__).read_bytes()).hexdigest()=='9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579'
    assert mode==28 and cfg.compress_ratios[0]==0
    site,=[k for k,m in model.named_modules() if k.endswith('.layers.0.self_attn')]
    attn=model.get_submodule(site)
    target=attn.dsa_attn.swa_cache_layer.kv_cache[0]
    state={}
    ev.update(site=site,scatter=0,reader=0)
    def layer(base,positions,*a,**kw):
        state['enabled']=positions.flatten().cpu().tolist()==list(range(64))
        try:return base(positions,*a,**kw)
        finally:state['enabled']=False
    def scatter(base,cache,idx,val):
        out=base(cache,idx,val)
        if state.get('enabled') and target.data_ptr()==cache.data_ptr():
            state['slots']=idx.cpu().tolist()
            state['source']=digest(val[0])
            ev['scatter']+=1
        return out
    def mla(base,q,*args,**kw):
        out=base(q,*args,**kw)
        if not state.get('enabled') or ev['calls'] or target.data_ptr()!=kw['ori_kv'].data_ptr():return out
        ev.update(calls=1,mask=kw['ori_mask_mode'],right=kw['ori_win_right'],ratio=kw['cmp_ratio'],
                  sparse=kw['ori_sparse_indices'] is not None,shape=list(q.shape),output_shape=list(out[0].shape))
        try:
            assert ev['ratio']==0 and ev['mask']==4 and ev['right']==0 and not ev['sparse']
            assert kw['cu_seqlens_q'].cpu().tolist()==[0,64] and kw['seqused_ori_kv'].cpu().tolist()==[64]
            assert q.shape==out[0].shape and q.ndim==3 and q.shape[0]==64 and q.shape[-1]==512
            assert kw['layout_q']=='TND' and kw['layout_kv']=='PA_BBND' and list(target.shape[1:])==[128,1,512]
            page=kw['ori_block_table'][0,0].item()
            assert 0<page<len(target) and state.get('slots')==[[page,i] for i in range(64)]
            k=target[page,0]
            assert digest(k)==state['source'] and kw['sinks'].data_ptr()==attn.attn_sink.data_ptr()
            # The reference is local to the first causal position. No replay of an NPU operator.
            ref,alt,masses=replay(q[0].cpu(),k.cpu(),kw['sinks'].detach().cpu(),float(kw['softmax_scale']))
            actual=out[0][0].cpu()
            ev.update(page=page,valid=[0],normal=digest(ref),observed=digest(actual),alternative=digest(alt),
                      different=int((ref!=actual).sum().item()),mass=digest(masses),sink=digest(kw['sinks']),
                      delta=int((ref!=alt).sum().item()),input_kv=digest(k),prefix=digest(out[0][1:]))
            direct=(masses[:,:1]*k.cpu().float()/masses.sum(1,keepdim=True)).to(ref)
            bits=direct.view(torch.int16)!=actual.view(torch.int16)
            ev.update(direct=digest(direct),signed_zeros=int((bits & (actual==0) & (direct==0)).sum()),
                      bit_mismatches=int(bits.sum()),actual_zero=int((actual==0).sum()))
            assert ev['different']==0 and ev['delta']>0 and ev['normal']==ev['observed']
            assert ev['bit_mismatches']==ev['signed_zeros']
        except AssertionError:
            import traceback,sys
            ev['gap']=traceback.extract_tb(sys.exc_info()[2])[-1].line
            return out
        if live:
            out[0][0].copy_(alt.to(out[0]))
            ev.update(writes=1,changed=ev['delta'])
        ev.update(used=digest(out[0][0]),preserved=digest(out[0][1:])==ev['prefix'] and digest(k)==ev['input_kv'])
        state['result']=out[0]
        return out
    def inverse(base,x,c,s,*a,**kw):
        matched=state.get('enabled') and 'result' in state and x.data_ptr()==state['result'].data_ptr()
        if matched:
            ev.update(reader=ev['reader']+1,inverse=kw.get('negate_sin'),seen=digest(x[0]))
        result=base(x,c,s,*a,**kw)
        if matched and ev['seen']==ev['used'] and ev['inverse']:
            ev.update(reads=ev['reads']+1,output=digest(x))
            ev['consumers'].append('inverse_partial_rotary')
        return result
    pins.bind(attn,'forward',layer)
    pins.bind(ds,'scatter_cache_sk',scatter)
    pins.bind(torch.ops._C_ascend,'npu_sparse_flash_mla',mla)
    pins.bind(torch.ops._C_ascend,'inplace_partial_rotary_mul',inverse)
