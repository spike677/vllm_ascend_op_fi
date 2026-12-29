"""Read-only verification of the shared W8A8 submitted pair and its real readers.

This adapter covers the reviewed integer path only. A logical layer may use
a different physical owner in a nested replay. Never infer it from tensor size.
"""
from dataclasses import dataclass

import torch

from .quant import same
from .quant_squeeze import validate_spans
from .service_gate import A8, geometry
from .service_projection_events import require, storage


@dataclass(frozen=True)
class Pair:
    layer: int
    gate: object
    down: object
    members: tuple
    member: int
    mode: str

    @classmethod
    def bind(cls, layer, ctl, rank, members):
        shared=ctl.layer
        group=ctl.moe_config.tp_group
        mode=ctl.parallel_mode().name
        require(ctl._select_mlp_path().name==A8 and ctl.situ_activation is None
                and getattr(shared,'expert_gate',None) is None,'SHARED_INT_ROUTE')
        require(list(group.ranks)==list(members) and len(set(members))==len(members)==group.world_size
                and 0<=group.rank_in_group<len(members) and members[group.rank_in_group]==rank,
                'SHARED_TP_GROUP')
        require(mode in ('TENSOR_PARALLEL','SHARED_EXPERT_DATA_PARALLEL_ONLY')
                and not ctl.moe_config.is_sequence_parallel,'SHARED_LAYOUT')
        up,down=shared.gate_up_proj,shared.down_proj
        width=geometry(shared)
        hidden=up.weight.shape[0]
        require(width>0 and width%2==0 and up.weight.shape==(hidden,width)
                and down.weight.shape==(width//2,hidden)
                and up.weight_scale_fp32.shape==up.weight_scale.shape
                and up.weight_scale_fp32.dtype==torch.float32,'SHARED_WIDTH')
        for m in (up,down):
            require(m.weight.dtype==torch.int8 and m.weight_scale.dtype==torch.bfloat16
                    and m.weight_scale.shape==(m.weight.shape[1],)
                    and getattr(m,'bias',None) is None,'SHARED_ENCODING')
        return cls(layer,up,down,tuple(members),group.rank_in_group,mode)


class ReadChain:
    """One invocation. No references are exported after checking the join."""
    def __init__(self, role, physical, spans, total, metadata):
        self.role=role
        self.physical=physical
        self.total=total
        self.metadata=metadata
        self.spans=tuple(spans)
        validate_spans(self.spans,total)
        self.phase='prepare'
        self.start=0
        self.rows=total
        if physical.mode=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
            tp=len(physical.members)
            require(tp>1 and type(metadata) is tuple and len(metadata)==2
                    and all(type(x) is int for x in metadata)
                    and metadata==(total,(-total)%tp),'SHARED_SPLIT')
            self.rows=(total+metadata[1])//tp
            self.start=physical.member*self.rows
        else:
            require(physical.mode=='TENSOR_PARALLEL' and metadata is None,'SHARED_TENSOR')
        stop=self.start+self.rows
        self.valid=sum(max(0,min(stop,s.stop)-max(self.start,s.start)) for s in self.spans)
        self.hidden=physical.gate.weight.shape[0]

    def prepared(self, x, pair, stream):
        require(self.phase=='prepare' and stream is not None and isinstance(pair,(list,tuple)) and len(pair)==2,
                'SHARED_PREPARE')
        q,s=pair
        require(x.shape==(self.rows,self.hidden) and x.dtype==torch.bfloat16
                and q.dtype==torch.int8 and q.shape==x.shape and s.dtype==torch.float32
                and s.shape in ((self.rows,), (self.rows,1))
                and len({storage(t) for t in (x,q,s)})==3,'SHARED_GATE_INPUT')
        self.q,self.s,self.stream=q,s,stream
        self.phase='gate'

    def check_matmul(self,args,kw,stream):
        gate=self.phase=='gate'
        require((gate or self.phase=='down') and stream==self.stream,'SHARED_QMM_ORDER')
        obj=self.physical.gate if gate else self.physical.down
        require(len(args)==3 and same(args[0],self.q) and same(args[1],obj.weight)
                and same(args[2],obj.weight_scale) and kw.get('bias') is None
                and set(kw)<= {'bias','pertoken_scale','output_dtype'}
                and kw['output_dtype']==(torch.int32 if gate else torch.bfloat16),'SHARED_QMM_OPERANDS')
        scale=kw['pertoken_scale']
        if gate:
            require(scale is None,'SHARED_INT32_OUTPUT')
        else:
            require(same(scale,self.s),'SHARED_DOWN_PAIR')
        return obj

    def matmul(self,args,kw,out,stream):
        obj=self.check_matmul(args,kw,stream)
        require(out.shape==(self.rows,obj.weight.shape[1])
                and out.dtype==kw['output_dtype'],'SHARED_QMM_OPERANDS')
        if self.phase=='gate':
            self.submitted=out
            self.phase='activation'
        else:
            self.down=out
            self.phase='output'

    def check_activation(self,args,kw,stream):
        require(self.phase=='activation' and stream==self.stream and not args
                and same(self.submitted,kw['x']) and same(self.s,kw['activation_scale'])
                and same(self.physical.gate.weight_scale_fp32,kw['weight_scale'])
                and kw['activate_left'] is True and kw['quant_mode']==kw['swiglu_mode']==1
                and all(kw.get(k) is None for k in ('bias','group_index','quant_scale','quant_offset')),
                'SHARED_ACTIVATION_OPERANDS')

    def activation(self,args,kw,pair,stream):
        self.check_activation(args,kw,stream)
        self.q,self.s=pair
        require(self.q.shape==(self.rows,self.physical.down.weight.shape[0]) and self.q.dtype==torch.int8
                and self.s.dtype==torch.float32 and self.s.shape in ((self.rows,), (self.rows,1)),'SHARED_ACTIVATION_PAIR')
        self.phase='down'

    def output(self,value):
        require(self.phase=='output' and value.shape==(self.total,self.hidden)
                and value.dtype==self.down.dtype,'SHARED_FINAL_SHAPE')
        if self.physical.mode=='TENSOR_PARALLEL':
            require(same(self.down,value),'SHARED_FINAL_INPUT')
        else:
            # Include only the mapped valid slice. Never count the padding rank.
            for s in self.spans:
                a,b=max(s.start,self.start),min(s.stop,self.start+self.rows)
                if a<b:
                    require(torch.equal(self.down[a-self.start:b-self.start].view(torch.int16),
                                        value[a:b].view(torch.int16)),'SHARED_GATHER_VALUE')
        self.source=value
        self.phase='reduce'

    def reduced(self,before,after):
        require(self.phase=='reduce' and same(self.source,before)
                and after.shape==before.shape and before.dtype==after.dtype,'SHARED_REDUCTION')
        self.operand=after
        self.original=after.clone()
        self.phase='add'

    def joined(self,args,result):
        require(self.phase=='add' and len(args)==2 and len(args[0])==len(args[1])==len(result)==1
                and same(self.operand,args[0][0]) and result[0].shape==self.operand.shape
                and result[0].dtype==self.operand.dtype
                and args[1][0].shape==self.operand.shape and args[1][0].dtype==self.operand.dtype,
                'SHARED_JOIN_INPUT')
        for span in self.spans:
            sl=slice(span.start,span.stop)
            require(torch.equal(self.original[sl].view(torch.int16),args[0][0][sl].view(torch.int16))
                    and torch.isfinite(self.original[sl]).all().item(),'SHARED_JOIN_CHANGE')
        self.phase='done'
        return dict(logical=self.role,physical=self.physical.layer,mode=self.physical.mode,
                    members=list(self.physical.members),member=self.physical.member,
                    rows=self.total,start=self.start,executed=self.rows,valid=self.valid,
                    path=A8,gate_scale='bf16_qmm',dequant_scale='fp32_swiglu',
                    down_scale='bf16_qmm',join='torch._foreach_add[0][0]',
                    consumed=bool(self.valid),injections=0)
