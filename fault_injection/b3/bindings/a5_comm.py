"""Change one already quantized message, never the MAX collective or a receive."""
import inspect
import torch

from .a5_device import active, require_edges
from .a5_float import scales, encode, decode, raw
from .guards import consensus
from .interfaces import check


def wire(kind, payload, hidden, world):
    check(payload.ndim==2 and payload.is_contiguous() and world>1 and hidden>0,'A5_TP_AXES')
    if kind=='a5_mxfp8_reduce':
        check(payload.dtype==torch.uint8 and hidden%64==0 and len(payload)%world==0
              and payload.size(1)==hidden+hidden//32, 'A5_TP_MXFP8')
        s=scales(payload[:,hidden:]).repeat_interleave(32,1)
        values=decode(payload[:,:hidden])
        decoded=values*s
        check(bool(torch.isfinite(decoded).all()),'A5_TP_NONFINITE')
        # Apply the local INT8 round trip in value space and re-encode once
        # against the existing block exponents. Never send a second scale.
        step=(decoded.abs().max()/127).clamp_min(torch.finfo(torch.float32).tiny)
        changed=(decoded/step).round().clamp(-127,127)*step
        private=payload.clone()
        private[:,:hidden].copy_(raw(encode(changed/s)))
    else:
        check(kind=='a5_int8_reduce' and payload.dtype==torch.int8 and payload.size(1)==hidden
              and bool((payload.int().abs()<=127//world).all()),'A5_TP_INT8')
        # Coarsen existing codes toward zero, retaining the native overflow bound.
        private=(payload.int().div(2,rounding_mode='trunc')*2).to(torch.int8)
    return private


def route(group):
    comm=getattr(group,'device_communicator',None)
    engine=getattr(comm,'quantized_ar',None)
    if engine is None or not active():
        return None
    from .linear import calls
    require_edges('npu_mm_reduce_scatter_base')
    cls=type(engine)
    check(engine.group is group.device_group and engine.world_size==len(group.ranks)
          and getattr(engine.all_reduce,'__func__',None) is cls.all_reduce
          and 'self.quantized_ar.all_reduce' in calls(type(comm).all_reduce),'A5_TP_COMM')
    if cls.__name__=='Mxfp8AllReduce':
        check({'self._pack','dist.all_to_all_single','self._partial','dist.all_gather_into_tensor'}
              <=set(calls(cls._all_reduce_full)) and 'self.quantize_op' in calls(cls._pack),'A5_TP_PACK')
        kind='a5_mxfp8_reduce'
    else:
        check(cls.__name__=='QuantizedAllReduce' and {'dist.all_reduce','torch_npu.npu_quantize',
              'torch_npu.npu_anti_quant'}<=set(calls(cls.all_reduce)), 'A5_TP_ROUTE')
        kind='a5_int8_reduce'
    return engine,kind


class Wire:
    def __init__(self,owner,group,route):
        self.engine,self.kind=route
        self.owner,self.group=owner,group
        self.pending=None
        self.sent=self.packet=None
        module=inspect.getmodule(type(self.engine))
        check(module.dist is torch.distributed,'A5_DIST')
        if self.kind=='a5_mxfp8_reduce':
            owner._bind(self.engine,'_pack',self.pack)
            owner._bind(module.dist,'all_to_all_single',self.exchange)
        else:
            owner._bind(module.torch_npu,'npu_quantize',self.quantize)
            owner._bind(module.dist,'all_reduce',self.sum)
        self.reduce_entry=module.dist.all_reduce

    def capture(self,base,x,*a,**kw):
        result=base(x,*a,**kw)
        if self.owner.active() and self.pending is not None:
            check(x.data_ptr()==self.pending.data_ptr() and x.numel()==self.pending.numel()
                  and self.packet is None,'A5_TP_PRODUCER')
            self.packet=result[0] if isinstance(result,tuple) else result
        return result

    pack=capture
    quantize=capture

    def private(self,x):
        out=None
        def make():
            nonlocal out
            check(self.sent is None and x is self.packet,'A5_TP_FIRST_READ')
            out=wire(self.kind,x,self.pending.size(-1),len(self.group.ranks))
            return self.kind,tuple(x.shape),str(x.dtype)
        consensus(self.group,make,'A5_TP_PAYLOAD')
        self.changed=int((out!=x).sum())
        self.sent=bool(self.changed)
        self.valid_changed=int((out[:self.valid]!=x[:self.valid]).sum()) if self.valid<len(out) else self.changed
        self.message=dict(branch=self.kind,stage='before_send',shape=list(x.shape),dtype=str(x.dtype))
        return out

    def exchange(self,base,receive,send,*a,**kw):
        if self.owner.active() and self.pending is not None and kw.get('group') is self.engine.group:
            send=self.private(send)
        return base(receive,send,*a,**kw)

    def sum(self,base,x,*a,**kw):
        if (self.owner.active() and self.pending is not None and kw.get('group') is self.engine.group
                and kw.get('op',torch.distributed.ReduceOp.SUM)==torch.distributed.ReduceOp.SUM):
            # Native INT8 SUM writes its result into q. Return it to the native
            # dequantizer in the same storage. The input hidden states never move.
            private=self.private(x)
            result=base(private,*a,**kw)
            x.copy_(private)
            return result
        return base(x,*a,**kw)

    def transmit(self,base,x,valid):
        self.pending=x
        self.valid=valid
        self.packet=self.sent=None
        try:
            return base(x)
        finally:
            self.pending=self.packet=None

    def forward(self,base,x):
        out=self.transmit(base,x,len(x))
        check(self.sent is not None,'A5_TP_UNCONSUMED')
        self.owner.reader.update(sum=out,changed=self.sent)
        self.owner.details[self.owner.reader['path']]=dict(branch=self.kind,stage='before_send')
        return out
