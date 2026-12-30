"""Dense decoder boundaries. A call frame lives for exactly one layer invocation."""
from functools import partial
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..primitives import mantissa
from .rms import CarriedResidual
from .guards import consensus, recomputed, reject
from ..quant import same
from ..service_position_ops import normalized_operand, logical_rows
from ..service_projection import require
from ..service_tp_operand import prepare


def unit_weight(norm,d):
    w=norm.weight
    if w is not None:
        require('weight' in norm._non_persistent_buffers_set and w.shape==(d,)
                and not w.requires_grad and torch.equal(w,torch.ones_like(w)), 'SHARED_NORM_WEIGHT')


def gate_input(x,spans):
    require(x.ndim==2 and x.shape[1]%2==0 and x.dtype==torch.bfloat16,'SWIGLU_LAYOUT')
    y=x.clone()
    n=x.shape[1]//2
    for span in spans:
        rows=slice(span.start,span.stop)
        y[rows,:n]=mantissa(x[rows,:n],0)
    return y


def shared_norm(x,y,norm,frame,spec):
    i=frame['index']
    t,d=frame['tokens'],frame['width']
    require(i in (0,1) and x.shape==y.shape==(t*frame['heads'][i],d),'SHARED_NORM_ORDER')
    frame['index']+=1
    if i==1:
        return y
    unit_weight(norm,d)
    shape=(t,-1,d)
    eps=getattr(norm,'variance_epsilon',getattr(norm,'eps',None))
    out=normalized_operand(y.reshape(shape),frame['spans'],spec,x=x.reshape(shape),
                           gamma=x.new_ones(d),epsilon=eps).reshape_as(y)
    frame['changed']=not torch.equal(out,y)
    return out


class ResidualRead(TorchDispatchMode):
    """Replace the residual at its real add, without touching the norm input."""
    def __init__(self,owner,x):
        self.owner=owner
        self.x=x
        self.operand=self.result=None

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if func==torch.ops.aten.add.Tensor and self.operand is not None and self.result is None:
            try:
                matches=len(args)>=2 and same(args[1],self.operand)
            except Exception as exc:
                reject(self.owner,exc,'residual_operand')
                matches=False
            if not matches:
                return func(*args,**(kwargs or {}))
            try:
                require(not kwargs and same(args[0],self.x),'RESIDUAL_READER')
                values=self.owner.source
                private=self.x.clone()
                require(values.ndim==2 and len(values)==len(private) and values.dtype==private.dtype,
                        'ATTENTION_DESTINATION')
                n=min(values.shape[1],private.shape[1])
                for s in self.owner.spans(len(private)):
                    private[s.start:s.stop,:n]=values[s.start:s.stop,:n]
            except Exception as exc:
                reject(self.owner,exc,'residual_add')
                self.operand=None
                return func(*args,**(kwargs or {}))
            self.result=func(private,self.operand)
            return self.result
        return func(*args,**(kwargs or {}))


class Decoder(CarriedResidual):
    def decoder_hooks(self):
        role=self.role
        if getattr(self.module,'branch','') in ('weighted_rms_norm','fused_residual_norm'):
            return self.carried_hooks()
        if role=='tp_local_quant_sum':
            from vllm.distributed.parallel_state import get_tp_group
            group=get_tp_group()
            require(tuple(group.ranks)==self.module.tp and len(group.ranks)>1,'TP_GROUP')
            from .a5_comm import route, Wire
            selected=route(group)
            self.wire=Wire(self,group,selected) if selected else None
            self._bind(group,'all_reduce',self.reduce)
        seen=set()
        for p,m in self.items:
            parent=self.runner.model.get_submodule(p.rsplit('.',1)[0])
            if role in ('rotary','norm'):
                self._bind(parent,'forward',partial(self.attention,p,parent))
                if m not in seen:
                    self._bind(m,'forward',partial(self.norm,m) if role=='norm' else partial(self.rope,m))
                    seen.add(m)
            elif role=='shared_gate':
                self._bind(m,'forward',partial(self.gate,p))
            elif role=='tp_local_quant_sum':
                self._bind(m,'forward',partial(self.row,p))
            elif role in ('mlp_output','residual_destination'):
                self._bind(parent,'forward',partial(self.block,p))
                self._bind(m,'forward',self.post)
                if role=='residual_destination':
                    self._bind(parent.self_attn.attn,'forward',self.raw)
                    self._bind(parent.pre_feedforward_layernorm,'forward',self.read_add)
            else:
                raise ValueError('DENSE_BRANCH')

    def attention(self,p,m,base,positions,hidden_states,*args,**kwargs):
        if not self.active():
            return base(positions,hidden_states,*args,**kwargs)
        t=len(hidden_states)
        require(self.reader is None,'ATTENTION_REENTRY')
        f=self.reader=dict(index=0,tokens=t,heads=(m.num_heads,m.num_kv_heads),
                           width=self.g['head_dim'],spans=self.spans(t),positions=positions)
        try:
            result=base(positions,hidden_states,*args,**kwargs)
            norm=self.role=='norm'
            require(f['index']==(2 if norm else 1),'ATTENTION_CALLS')
            self.record(p,f['changed'],q=int(norm),k_untouched=int(norm),rotary=int(not norm))
            return result
        finally:
            self.reader=None

    def norm(self,m,base,x,*args,**kwargs):
        y=base(x,*args,**kwargs)
        if not self.active() or self.reader is None:
            return y
        return shared_norm(x,y,m,self.reader,self.spec)

    def rope(self,m,base,positions,*args,**kwargs):
        f=self.reader
        if not self.active() or f is None:
            return base(positions,*args,**kwargs)
        require(not f['index'] and same(positions,f['positions']),'ROTARY_INPUT')
        limit=self.runner.vllm_config.model_config.hf_text_config.max_position_embeddings
        stride=None
        if self.spec.mode=='offset_wraparound':
            table=m.cos_sin_cache
            stride=table.stride(0)*table.element_size()
            limit=min(limit,len(table))
            require(stride>0,'POSITION_STRIDE')
            self.details['offset']=dict(stride_bytes=stride,first_wrap=((1<<(self.spec.gain-1))+stride-1)//stride)
        mapped=logical_rows(positions,f['spans'],limit,self.spec,stride=stride)
        f.update(index=1,changed=not torch.equal(positions,mapped))
        return base(mapped,*args,**kwargs)

    def gate(self,p,base,x,*args,**kwargs):
        if not self.active():
            return base(x,*args,**kwargs)
        private=gate_input(x,self.spans(len(x)))
        result=base(private,*args,**kwargs)
        self.record(p,not torch.equal(x,private),dense_swiglu=1)
        return result

    def block(self,p,base,positions,hidden_states,*args,**kwargs):
        if not self.active():
            return base(positions,hidden_states,*args,**kwargs)
        require(self.reader is self.source is None,'BLOCK_REENTRY')
        try:
            if self.role=='residual_destination':
                with ResidualRead(self,hidden_states) as self.reader:
                    result=base(positions,hidden_states,*args,**kwargs)
                require(self.reader.result is not None and same(result[1],self.reader.result),'RESIDUAL_RETURN')
                self.record(p,attention_add=1)
            else:
                self.reader=dict(positions=positions)
                result=base(positions,hidden_states,*args,**kwargs)
                require(recomputed(result[0],result[1]+self.reader['value']),'MLP_RETURN')
                self.record(p,self.reader['changed'],mlp_add=1)
            return result
        finally:
            self.reader=self.source=None

    def raw(self,base,*args,**kwargs):
        result=base(*args,**kwargs)
        if self.active():
            from vllm.distributed.parallel_state import get_tp_group
            tp=get_tp_group()
            def layout():
                require(tuple(tp.ranks)==self.module.tp and self.source is None
                        and isinstance(self.reader,ResidualRead),'DESTINATION_HEADS')
                return tuple(result.shape),str(result.dtype)
            consensus(tp,layout,'DESTINATION_LAYOUT')
            self.source=tp.all_gather(result,dim=-1)
        return result

    def read_add(self,base,x,*args,**kwargs):
        if self.active():
            require(self.reader.result is not None and same(x,self.reader.result),'RESIDUAL_READ')
        return base(x,*args,**kwargs)

    def post(self,base,*args,**kwargs):
        y=base(*args,**kwargs)
        if not self.active():
            return y
        if self.role=='residual_destination':
            self.reader.operand=y
            return y
        private=y.clone()
        pos=self.reader['positions']
        require(pos.ndim==1 and len(pos)==len(y),'MLP_POSITIONS')
        for s in self.spans(len(y)):
            part=slice(s.start,s.stop)
            private[part]=torch.where((pos[part]%self.spec.gain==0)[:,None],0,y[part])
        self.reader.update(value=private,changed=not torch.equal(private,y))
        return private

    def row(self,p,base,*args,**kwargs):
        if not self.active():
            return base(*args,**kwargs)
        require(self.reader is None,'TP_REENTRY')
        self.reader=dict(path=p)
        try:
            result=base(*args,**kwargs)
            require('sum' in self.reader and same(result[0],self.reader['sum']),'TP_SUM_RETURN')
            self.record(p,self.reader['changed'],tp_sums=1)
            return result
        finally:
            self.reader=None

    def reduce(self,base,x,*args,**kwargs):
        if not self.active():
            return base(x,*args,**kwargs)
        from vllm.distributed.parallel_state import get_tp_group
        packet=None
        def prepare_sum():
            nonlocal packet
            if self.reader is None:
                return None
            require(not args and not kwargs and 'sum' not in self.reader,'TP_SUM_CALL')
            if getattr(self,'wire',None) and self.wire.engine._skip_reason(x) is None:
                return self.reader['path'],self.wire.kind,tuple(x.shape)
            packet=prepare(x,len(x),self.g['hidden_size'])
            return self.reader['path'],tuple(x.shape),str(x.dtype)
        consensus(get_tp_group(),prepare_sum,'TP_SUM_LAYOUT')
        if packet is None:
            if self.reader is not None and getattr(self,'wire',None):
                return self.wire.forward(base,x)
            return base(x,*args,**kwargs)
        result=base(packet.tensor)
        packet.verify_source(x)
        self.reader.update(sum=result,changed=bool(packet.changed))
        return result
