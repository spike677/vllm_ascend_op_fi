"""Dense decoders whose next RMSNorm consumes a carried residual."""
from functools import partial
import torch

from ..quant import same
from ..service_position_ops import normalized_operand
from ..service_projection import require
from .guards import consensus, recomputed


def parameters(norm,width):
    w=norm.weight
    eps=norm.variance_epsilon
    require(isinstance(w,torch.nn.Parameter) and getattr(norm,'has_weight',True) and w.shape==(width,)
            and w.dtype in (torch.bfloat16,torch.float32) and type(eps) is float and 0<eps<1
            and not getattr(norm,'bias_loaded',False),'RMS_PARAMETERS')
    # Loaded RMSNorm Parameters can retain requires_grad under inference_mode.
    return w.detach(),eps


def next_norm(model,path):
    root,i,_=path.rsplit('.',2)
    layers=model.get_submodule(root)
    owner=model.get_submodule(root.rsplit('.',1)[0])
    return layers[int(i)+1].input_layernorm if int(i)+1<len(layers) else owner.norm


def validate_norm(runner,path,m,parent,g,branch):
    from .linear import calls,method
    leaf=path.rsplit('.',1)[1]
    edges=calls(method(parent,'forward',('positions','hidden_states')))
    require('self.'+leaf in edges and getattr(parent,leaf) is m,'RMS_OWNER')
    norm=next_norm(runner.model,path) if leaf=='mlp' else m
    w,eps=parameters(norm,g['hidden_size'])
    require(bool(torch.isfinite(w).all()) and eps==runner.vllm_config.model_config.hf_text_config.rms_norm_eps,
            'RMS_GAMMA')
    if branch=='weighted_rms_norm':
        incoming=leaf=='input_layernorm'
        reader=parent.self_attn if incoming else parent.mlp
        target='self.qkv_proj' if incoming else 'self.gate_up_proj'
        require(('self.self_attn' if incoming else 'self.mlp') in edges and
                target in calls(type(reader).forward),'RMS_READER')
    else:
        method(parent,'forward',('residual',))
        require({'self.self_attn','self.post_attention_layernorm','self.mlp'}<=set(edges),
                'RESIDUAL_READER')


def normalized(x,result,residual,norm,spans,spec):
    """An add+norm returns (normalized, sum). Preserve the second output by identity."""
    w,eps=parameters(norm,x.shape[-1])
    if residual is not None:
        require(isinstance(result,tuple) and len(result)==2 and recomputed(result[1],x+residual),
                'RMS_RESIDUAL')
        y,source=result
    else:
        y,source=result,x
    require(x.ndim==2 and x.shape==y.shape and x.device==w.device and
            bool(torch.isfinite(y).all()),'RMS_SHAPE')
    out=normalized_operand(y,spans,spec,x=source,gamma=w,epsilon=eps)
    require(bool(torch.isfinite(out).all()),'RMS_OUTPUT')
    return (out if residual is None else (out,source)),out,not torch.equal(out,y)


class CarriedResidual:
    def carried_hooks(self):
        for p,m in self.items:
            parent=self.runner.model.get_submodule(p.rsplit('.',1)[0])
            if self.role=='norm':
                upstream=p.endswith('.input_layernorm')
                reader=parent.self_attn.qkv_proj if upstream else parent.mlp.gate_up_proj
                self._bind(m,'forward',partial(self.weighted,p,m))
                self._bind(reader,'forward',partial(self.read_weighted,p))
            elif self.role=='mlp_output':
                self._bind(parent,'forward',partial(self.carry_block,p))
                self._bind(m,'forward',partial(self.mlp_operand,p))
                self._bind(next_norm(self.runner.model,p),'forward',partial(self.read_mlp,p))
            else:
                self._bind(parent.self_attn.attn,'forward',partial(self.raw_heads,p))
                self._bind(m,'forward',partial(self.add_destination,p))

    def weighted(self,p,m,base,x,*args,**kwargs):
        y=base(x,*args,**kwargs)
        if not self.active():
            return y
        require(self.reader is None,'RMS_OVERLAP')
        residual=args[0] if args else kwargs.get('residual')
        output,private,changed=normalized(x,y,residual,m,self.spans(len(x)),self.spec)
        self.reader=p,private,changed
        return output

    def read_weighted(self,p,base,x,*args,**kwargs):
        if not self.active():
            return base(x,*args,**kwargs)
        frame,self.reader=self.reader,None
        require(frame is not None and frame[0]==p and same(x,frame[1]),'RMS_PROJECTION')
        y=base(x,*args,**kwargs)
        self.record(p,frame[2],weighted_norm=1,projection_read=1)
        return y

    def carry_block(self,p,base,positions,hidden_states,*args,**kwargs):
        if self.active():
            self.carry_position=p,positions
        try:
            return base(positions,hidden_states,*args,**kwargs)
        finally:
            self.carry_position=None

    def mlp_operand(self,p,base,*args,**kwargs):
        y=base(*args,**kwargs)
        if not self.active():
            return y
        key,pos=self.carry_position
        require(key==p and y.ndim==2 and pos.shape==(len(y),) and self.reader is None,'MLP_POSITIONS')
        private=y.clone()
        for span in self.spans(len(y)):
            sl=slice(span.start,span.stop)
            private[sl]=torch.where((pos[sl]%self.spec.gain==0)[:,None],0,y[sl])
        self.reader=p,private,not torch.equal(y,private)
        return private

    def read_mlp(self,p,base,x,residual,*args,**kwargs):
        if not self.active():
            return base(x,residual,*args,**kwargs)
        frame,self.reader=self.reader,None
        require(frame is not None and frame[0]==p and same(x,frame[1]),'MLP_RMS_READER')
        expected=x+residual
        out=base(x,residual,*args,**kwargs)
        require(recomputed(out[1],expected),'MLP_RMS_SUM')
        self.record(p,frame[2],next_norm_add=1)
        return out

    def raw_heads(self,p,base,*args,**kwargs):
        out=base(*args,**kwargs)
        if self.active():
            from vllm.distributed.parallel_state import get_tp_group
            tp=get_tp_group()
            def layout():
                require(tuple(tp.ranks)==self.module.tp and self.source is None and out.ndim==2,
                        'DESTINATION_HEADS')
                return p,tuple(out.shape),str(out.dtype)
            consensus(tp,layout,'DESTINATION_LAYOUT')
            self.source=p,tp.all_gather(out,dim=-1)
        return out

    def add_destination(self,p,base,x,residual,*args,**kwargs):
        if not self.active():
            return base(x,residual,*args,**kwargs)
        from vllm.distributed.parallel_state import get_tp_group
        frame,self.source=self.source,None
        private=None
        def proposal():
            nonlocal private
            require(frame is not None and frame[0]==p and frame[1].dtype==residual.dtype and
                    x.shape==residual.shape and len(x)==len(frame[1]),'RESIDUAL_DESTINATION')
            private=residual.clone()
            width=min(frame[1].shape[-1],x.shape[-1])
            for span in self.spans(len(x)):
                sl=slice(span.start,span.stop)
                private[sl,:width]=frame[1][sl,:width]
            return p,tuple(x.shape),width
        consensus(get_tp_group(),proposal,'DESTINATION_LAYOUT')
        expected=x+private
        changed=not torch.equal(private,residual)
        out=base(x,private,*args,**kwargs)
        require(recomputed(out[1],expected),'DESTINATION_SUM')
        self.record(p,changed,attention_add=1)
        return out
