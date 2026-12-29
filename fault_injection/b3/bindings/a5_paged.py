"""MXFP8 QFA page views. Scale planes have different K and V token strides."""
import torch
from hashlib import sha256
from functools import partial

from .a5_float import scales,raw,encode,decode
from .a5_device import active
from .interfaces import check
from .paged_agreement import checked_bytes, decide, reason, distinct
from .declarations import kv_partition


def selected(impl):
    if type(impl).__name__!='AscendC8MXFPAttentionBackendImpl':
        return False
    from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl
    from .linear import method,calls
    check(active() and type(impl) is AscendC8MXFPAttentionBackendImpl and
          impl.sliding_window is None and
          getattr(impl,'kv_sharing_target_layer_name',None) is None and
          'quant_flash_attn' in calls(method(impl,'_run_qfa',('quant_query','kv_cache','seqused_kv'))) and
          'scatter_mxfp_pa_nz_kv_cache' in calls(method(impl,'reshape_and_cache',('quant_key','kv_cache'))),
          'PAGED_QFA_SITE')
    return True


class Pages:
    def __init__(self,cache):
        k,v,ks,vs=cache
        self.blocks,self.heads,frags,self.size,last=k.shape
        n,h,f,b,d=k.shape
        self.dim=f*d
        check(b%64==0 and d==32 and f%2==0 and k.shape==v.shape
              and k.dtype==v.dtype==torch.float8_e4m3fn and ks.dtype==vs.dtype==torch.uint8
              and ks.shape==(n,h,b//16,f//2,16,2) and vs.shape==(n,h,2*f,b//64,16,2),
              'PAGED_QFA_LAYOUT')
        pitch=k.stride(0)
        end=k.data_ptr()
        for section in (k,ks,v,vs):
            check(section.data_ptr()==end and section.stride(0)==pitch and section[0].is_contiguous()
                  and section.device==k.device and section.untyped_storage().data_ptr()==
                  k.untyped_storage().data_ptr(),'PAGED_QFA_STRIDE')
            end+=section[0].numel()
        check(end-k.data_ptr()<=pitch,'PAGED_QFA_PITCH')
        self.k,self.v=k.view(torch.uint8),v.view(torch.uint8)
        self.ks,self.vs=ks,vs

    def row(self,b,i):
        check(0<b<self.blocks and 0<=i<self.size,'PAGED_QFA_SLOT')
        return (self.k[b,:,:,i],self.v[b,:,:,i],self.ks[b,:,i//16,:,i%16],
                self.vs[b,:,:,i//64,:,(i//32)%2])

    def values(self,b,i):
        k,v,ks,vs=self.row(b,i)
        return (decode(k)*scales(ks).flatten(1).unsqueeze(-1)).flatten(1), (
                decode(v).flatten(1)*scales(vs).flatten(1))

    def gather(self,ids,length):
        ix=torch.tensor(ids,dtype=torch.long,device=self.k.device)
        def take(t):
            return t.index_select(0,ix)
        def rows(t):
            return take(t).permute(0,3,1,2,4).reshape(-1,self.heads,self.dim)[:length]
        ks=take(self.ks).permute(0,2,4,1,3,5).reshape(-1,self.heads,self.dim//32)[:length]
        vs=take(self.vs).permute(0,3,5,1,2,4).reshape(-1,self.heads,self.dim)[
                :(length+31)//32].repeat_interleave(32,dim=0)[:length]
        return (decode(rows(self.k))*scales(ks).repeat_interleave(32,-1),
                decode(rows(self.v))*scales(vs))

    def edits(self,b,i,spec):
        k,v,s,_=self.row(b,i)
        if spec.mode=='tail_column':
            private=v.clone()
            private.view(self.heads,-1)[:,-spec.gain:]=0
            return [(v,private)]
        if spec.mode=='misdirect_kv':
            cur,prev,seed=[self.row(b,i-j) for j in range(3)]
            check(torch.equal(cur[3],prev[3]) and torch.equal(seed[3],prev[3]),'PAGED_QFA_V_SCALE')
            return [(a,c.clone()) for src,dst in ((cur,seed),(prev,cur))
                    for a,c in zip(src[:3],dst[:3],strict=True)]
        check(spec.mode=='key_post_int4','PAGED_QFA_MODE')
        keys,_=self.values(b,i)
        step=keys.abs().amax(-1,keepdim=True).clamp_min(1e-30)/(7*spec.gain)
        modified=(keys/step).round().clamp(-7,7)*step
        return [(k,raw(encode(modified.reshape_as(k)/scales(s).flatten(1).unsqueeze(-1))))]


def install(owner,path,a):
    if not hasattr(owner,'qfa'):
        owner.qfa={}
    owner._bind(a,'reshape_and_cache',partial(publish,owner,path))
    owner._bind(a,'_run_qfa',partial(read,owner,path,a))


def publish(owner,path,base,quant_key,quant_value,key_scale,kv_cache,attn_metadata):
    out=base(quant_key,quant_value,key_scale,kv_cache,attn_metadata)
    if owner.active() and len(quant_key)==1:
        owner.qfa[path]=(quant_key,quant_value,key_scale,attn_metadata)
    return out


def read(owner,path,a,base,quant_query,query_scale,kv_cache,attn_metadata,**kw):
    from .paged import temporary,addresses,proxy,same,digest
    def native():
        return base(quant_query,query_scale,kv_cache,attn_metadata,**kw)
    if not owner.active():
        return native()
    source=owner.qfa.pop(path,None)
    meta=attn_metadata
    tp=owner.module.tp
    mode=owner.spec.mode
    packet=dict(rank=tp[owner.module.member],identity=(path,mode,owner.spec.gain,owner.steps),state='skip')
    pairs=[]
    proof=b''
    mass=mode=='first_key_mass'
    try:
        if kw['num_tokens']==1 and len(owner.frame[1])==1 and meta.attn_state.name=='DecodeOnly':
            check(source and meta is source[3] and meta.causal and kw['max_seqlen_q']==1 and
                  int(kw['cu_seqlens_q'][1])==1,'PAGED_QFA_OWNER')
            page=Pages(kv_cache)
            length=int(kw['seqused_kv'][0])
            slot=int(meta.slot_mapping[0])
            start,ids=addresses(meta.block_tables[0],length,page.size,page.blocks,slot,None)
            check(0 not in ids and length*page.heads*page.dim<=8388608,
                  'PAGED_QFA_BUDGET')
            b,i=divmod(slot,page.size)
            now=page.row(b,i)
            check(all(torch.equal(t,raw(x).reshape_as(t)) for t,x in zip(now[:3],source[:3],strict=True)),
                  'PAGED_QFA_PUBLISH')
            part=kv_partition(owner.g['num_attention_heads'],owner.g['num_key_value_heads'],
                              len(tp),owner.module.member)
            check(page.heads==part['kv'] and page.dim==a.head_size,'PAGED_QFA_HEADS')
            req=next(iter(owner.frame[1]))
            packet.update(identity=packet['identity']+(sha256(str(req).encode()).hexdigest(),length,start,page.size,None),replicas=part['replicas'])
            ready=True
            if mode=='misdirect_kv':
                prior=owner.page_history.get(path,[])
                owner.page_history[path]=prior[-1:]+[(req,length,slot,digest(now))]
                ready=i>=2 and len(prior)==2 and all(prior[-d][:3]==(req,length-d,slot-d) for d in (1,2))
                if ready:
                    check(all(prior[-d][3]==digest(page.row(b,i-d)) for d in (1,2)), 'PAGED_HISTORY')
            if ready:
                def observed():
                    if mass:
                        return page.gather(ids,length)
                    begin=i-2 if mode=='misdirect_kv' else i
                    return tuple(torch.stack(items) for items in zip(*(page.values(b,j) for j in range(begin,i+1))))
                scope=tuple(t.bfloat16() for t in observed())
                packet.update(shapes=tuple(tuple(t.shape) for t in scope),
                              dtypes=tuple(str(t.dtype) for t in scope),state='ready')
                def local_digest():
                    return digest(t for j in range(i-(2 if mode=='misdirect_kv' else 0),i+1)
                                  for t in page.row(b,j))
                before=local_digest()
                if mode=='misdirect_kv':
                    packet['distinct']=distinct(scope)
                proof=checked_bytes(scope)
                if not mass:
                    pairs=page.edits(b,i,owner.spec)
    except Exception as exc:
        packet['error']=reason(exc)
    problem,diag=decide(tp,'prepare',packet,proof)
    if problem:
        if problem!='skip':
            owner._reject(problem,dict(path=path),diag)
        return native()
    from contextlib import ExitStack
    prep=diag
    stack=ExitStack()
    installed=b''
    try:
        changed=stack.enter_context(temporary(pairs))
        installed=checked_bytes(tuple(t.bfloat16() for t in observed()))
        written=local_digest()
        check((written!=before)==changed,'PAGED_WRITE')
    except Exception as exc:
        packet['error']=reason(exc)
    try:
        problem,diag=decide(tp,'write',packet,installed)
        if problem:
            owner._reject(problem,dict(path=path),diag)
        else:
            result=native()
    finally:
        try:
            stack.close()
            restored=local_digest()
            check(restored==before,'PAGED_RESTORE')
        except Exception as exc:
            packet['error']=reason(exc)
    final,end=decide(tp,'restore',packet)
    if final=='PAGED_RESTORE':
        owner._reject(final,dict(path=path),end)
        raise RuntimeError(final)
    if final and not problem:
        owner._reject(final,dict(path=path),end)
        return result
    if problem:
        return native()
    owner.details[path]=dict(reader='quant_flash_attn',length=length,slot=slot,restored=len(pairs))
    owner.details[path]['agreement']=dict(before=before,read=written,restored=restored,
        local_exact=True,**{k:max(prep[k] or 0,diag[k] or 0) for k in ('max_abs','max_rel','max_ulp')})
    if mass:
        q=decode(quant_query).reshape(a.num_heads,-1)*scales(raw(query_scale)).reshape(
            a.num_heads,-1).repeat_interleave(32,-1)
        normal,private=proxy(q,*scope,a.scale,owner.spec.gain)
        check(torch.allclose(result[0].reshape_as(normal).float(),normal.float(),rtol=.05,atol=.05),
              'PAGED_QFA_RECOMPUTE')
        private=private.to(result.dtype)
        owner.reader=dict(path=path,private=private,changed=not same(result[0].reshape_as(private),private),
                          diag=dict(path=path),ticket=packet)
        result[0].copy_(private.reshape_as(result[0]))
    else:
        owner.record(path,changed,published=1,consumed=1,restored=1)
    return result
