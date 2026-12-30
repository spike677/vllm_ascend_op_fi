"""A5 linear apply -> DQ -> QMM. Only the first, exact reader gets a private packet."""
import sys
import torch

from .a5_float import raw, scales, store_scale, decode, encode, activation, layout
from .a5_device import require_edges
from .interfaces import check
from ..service_projection import PersistentOperands
from ..service_snapshot_budget import OBJECT
from ..storage import Snapshot

SCHEMES={
    'AscendW8A8MXFP8DynamicLinearMethod':('W8A8_MXFP8','w8a8.w8a8_mxfp8'),
    'AscendW8A8MXFP8DSDynamicLinearMethod':('W8A8_MXFP8','w8a8.w8a8_mxfp8'),
    'AscendW4A4MXFP4DynamicLinearMethod':('W4A4_MXFP4','w4a4.w4a4_mxfp4'),
    'AscendW8A8FP8DynamicLinearMethod':('W8A8FP8_DYNAMIC','w8a8.w8a8fp8_dynamic'),
    'AscendNativeFp8BlockLinearMethod':('fp8_native','w8a8.fp8_block'),
}


def scheme(layer):
    outer=layer.quant_method
    obj=getattr(outer,'quant_method',outer)
    if type(obj).__name__=='AscendFp8BlockLinearMethod':
        check(obj.use_mxfp8,'FUSED_SOURCE_UNEXPOSED')
        obj=obj.mxfp8_method
    return obj


def fmt(layer):
    return SCHEMES[type(scheme(layer)).__name__][0]


def floating(layer):
    return hasattr(layer,"quant_method") and type(scheme(layer)).__name__ in SCHEMES


def producer(kind):
    if kind=='fp8_native':
        return 'npu_dynamic_block_quant'
    return 'npu_dynamic_mx_quant' if 'MXFP' in kind else 'npu_dynamic_quant'


def validate(layer,k,n,expected):
    from .linear import calls,method
    obj=scheme(layer)
    check(floating(layer) and fmt(layer)==expected,'A5_LINEAR_FORMAT')
    module=sys.modules['vllm_ascend.quantization.methods.'+SCHEMES[type(obj).__name__][1]]
    check(type(obj) is getattr(module,type(obj).__name__), 'A5_SCHEME')
    fn=method(obj,'apply',('layer','x','bias'))
    if expected=='W8A8FP8_DYNAMIC':
        check('super().apply' in calls(fn) and obj.act_quant_type==torch.float8_e4m3fn,'A5_SUPER')
        fn=type(obj).__base__.apply
    edges=calls(fn)
    if 'self._quantize_input' in edges:
        edges+=calls(method(obj,'_quantize_input',('layer','x')))
    check({'torch_npu.'+producer(expected),'torch_npu.npu_quant_matmul'}<=set(edges),'A5_QMM_EDGE')
    require_edges('npu_dynamic_quant','maybe_normalize_mxfp_scale_layout')
    w,s=layer.weight,layer.weight_scale
    fp4=expected=='W4A4_MXFP4'
    check(not (w.requires_grad or s.requires_grad) and w.device==s.device
          and getattr(layer,'bias',None) is None and w.shape==(k//(2 if fp4 else 1),n)
          and w.dtype==(torch.uint8 if fp4 else torch.float8_e4m3fn),'A5_WEIGHT_LAYOUT')
    if 'MXFP' in expected:
        check(obj.group_size==32 and k%32==0 and s.shape==((k+63)//64,n,2)
              and str(s.dtype) in ('torch.uint8','torch.float8_e8m0fnu'),'A5_WEIGHT_SCALE')
    elif expected=='fp8_native':
        check(s.dtype==torch.float32 and s.shape==((k+127)//128,(n+127)//128),'A5_BLOCK_SCALE')
    else:
        check(s.dtype==torch.float32 and s.shape==(n,),'A5_CHANNEL_SCALE')
        # No weight reconstruction here. The original QMM receives every
        # additional argument, including the operator's own offset data.
    scales(s)
    return obj


def fields(layer,mode):
    """Count an alias once. Reject a partial alias or an unproven derivative."""
    names=(('weight','_mxfp8_weight_buf') if mode=='weight' else
           ('weight_scale','_mxfp8_scale_buf','weight_scale_fp32'))
    primary=getattr(layer,names[0])
    selected={}
    owners={}
    for key in names:
        t=getattr(layer,key,None)
        if t is None:
            continue
        storage=t.untyped_storage()
        check(t.device==primary.device and not t.requires_grad and t.storage_offset()==0
              and t.numel()*t.element_size()==storage.nbytes() and
              torch._debug_has_internal_overlap(t)==0,'A5_STORAGE')
        ptr=storage.data_ptr()
        if ptr in owners:
            old=owners[ptr]
            check(old.dtype==t.dtype and old.shape==t.shape and old.stride()==t.stride(),'A5_ALIAS')
            continue
        owners[ptr]=t
        selected[key]=t
    return selected


def derived(source,other,mode):
    if mode=='weight':
        check(source.dtype==other.dtype,'A5_COPY_TYPE')
        a,b=raw(source),raw(other)
    else:
        a,b=scales(source),scales(other)
    if a.shape==b.shape and torch.equal(a,b):
        return
    if a.ndim==3:
        a=a.transpose(0,1).flatten(1)
    else:
        check(a.ndim==2,'A5_COPY_LAYOUT')
        a=a.T
    check(a.shape==b.shape and torch.equal(a,b),'A5_DERIVED_DRIFT')


class StreamLease(PersistentOperands):
    """Dense non-overlapping views are visited in physical storage order."""
    def operands(self):
        return {k:torch.as_strided(t,(t.numel(),),(1,)) for k,t in fields(self.module,self.mode).items()}

    def install(self):
        from .restart import _digest, _blocks, _key
        items=list(fields(self.module,self.mode).values())
        for other in items[1:]:
            derived(items[0],other,self.mode)
        tensors=list(self.operands().values())
        self.layout=[_key(t)[1:] for t in tensors]
        self.initial=[_digest(t) for t in tensors]
        fp4=fmt(self.module)=='W4A4_MXFP4'
        if self.mode!='weight':
            peak=torch.stack([scales(p).amax() for p in _blocks(tensors[0])]).amax()*self.spec.gain
        for t in tensors:
            delta=0
            for block in _blocks(t):
                if self.mode=='weight':
                    new=encode(decode(block,fp4)+self.spec.gain,fp4).view(t.dtype)
                else:
                    new=store_scale(peak.expand_as(block),block)
                delta+=int((raw(block)!=raw(new)).sum())
                self.started=True
                block.copy_(new)
                check(torch.equal(raw(block),raw(new)),'A5_WRITE')
            check(delta>0,'A5_NO_CHANGE')
            self.changed.append(delta)
            self.sealed.append(_digest(t))

    def verify(self):
        from .restart import _digest
        check(self.sealed==[_digest(t) for t in self.operands().values()],'A5_WRITE')

    def reloaded(self):
        from .restart import _key, checked_fields
        fields=self.operands()
        check([_key(t)[1:] for t in fields.values()]==self.layout,'A5_RELOAD_OWNER')
        return checked_fields(fields,self.initial)


class FloatLease(PersistentOperands):
    def operands(self):
        return fields(self.module,self.mode)

    def prepare(self):
        check(not self.changes and not self.sealed and not getattr(self,'prepared',None),'A5_PREPARED')
        items=list(self.operands().values())
        self.prepared=[Snapshot(t,OBJECT[self.mode]) for t in items]
        for other in items[1:]:
            derived(items[0],other,self.mode)
        self.before_write()

    def install(self):
        self.before_write()
        tensors=[snap.tensor for snap in self.prepared]
        gain=self.spec.gain
        fp4=fmt(self.module)=='W4A4_MXFP4'
        if self.mode=='weight':
            # Offset decoded units, saturate at the representable maximum.
            # Packed weights are K-major after the loader transposes [N,K/2].
            updates=[encode(decode(t,fp4)+gain,fp4).view(t.dtype) for t in tensors]
        else:
            top=scales(tensors[0]).max()*gain
            updates=[store_scale(top.expand(t.shape),t).clone(memory_format=torch.contiguous_format) for t in tensors]
            for other in updates[1:]:
                derived(updates[0],other,self.mode)
        for snap,value in zip(self.prepared,updates,strict=True):
            delta=int((raw(snap.tensor)!=raw(value)).sum())
            check(delta>0,'A5_NO_CHANGE')
            self.changes.append(snap)
            self.changed.append(delta)
            snap.tensor.copy_(value)
            check(torch.equal(raw(snap.tensor),raw(value)),'A5_WRITE')
        self.sealed=[s.digest() for s in self.changes]
        self.verify()


def consume(owner,path,layer,x,spans,base,args,kw,lease):
    from ..quant import same
    from ..service_qsa_input import _stream
    check(len(args)==3 and len(owner.pending)==2 and
          all(same(a,b) for a,b in zip((args[0],kw['pertoken_scale'],args[1],args[2]),
              (*owner.pending,layer.weight,layer.weight_scale),strict=True)),'A5_PACKET')
    q,s=owner.pending
    kind=fmt(layer)
    fp4=kind=='W4A4_MXFP4'
    block=32 if 'MXFP' in kind else 128 if kind=='fp8_native' else None
    if block:
        check(kw['group_sizes']==[1,1 if block==32 else 128,block],'A5_QMM_GROUP')
    if block==32:
        check(kw['scale_dtype']==kw['pertoken_scale_dtype']==owner.ops.float8_e8m0fnu,'MX_DTYPE')
        if fp4:
            check(kw['x1_dtype']==kw['x2_dtype']==owner.ops.float4_e2m1fn_x2,'FP4_DTYPE')
    check(q.dtype in ((torch.uint8,getattr(torch,'float4_e2m1fn_x2',None))
          if fp4 else (torch.float8_e4m3fn,)), 'A5_ACTIVATION')
    before=(q,s)
    if lease is not None:
        lease.verify()
        delta=sum(lease.changed)
    else:
        previous=None
        if owner.history:
            if owner.history.positions is None:
                owner.history.prepare(owner.batch,owner.frame[0],spans,_stream())
            count=layout(s,len(x),x.size(1),block or x.size(1))
            v=scales(s).reshape(len(x),-1)[:,:count].contiguous()
            previous=owner.history.plan(path,v,spans,_stream(),vector=True).operand[:spans[-1].stop]
        q,s,delta=activation(q,s,x,spans,owner.spec,fp4=fp4,block=block,previous=previous)
    check(all(a is b for a,b in zip(before,owner.pending,strict=True)),'A5_READER_DRIFT')
    result=base(q,args[1],args[2],**dict(kw,pertoken_scale=s))
    if lease is not None:
        lease.verify()
    owner.record(path,delta>0,float_packet_reads=1,changed_bytes=delta)
    owner.details.setdefault(path,{}).update(format=kind,block=block,consumer='npu_quant_matmul')
    owner.reader=owner.pending=None
    return result
