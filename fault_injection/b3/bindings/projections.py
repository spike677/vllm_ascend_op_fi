"""Independent linear producers and unshared DQ packets. No QSA reader assumption."""
from ..service_catalogue import COMPUTE_MODES, FLOAT_COMPUTE
from functools import partial
import torch
from ..quant import same
from . import a5_projection as a5
from .guards import consensus, recomputed
from ..quant_squeeze_join import invoke_qmm
from ..service_projection import require, PersistentOperands
from ..service_qsa_input import _stream
from ..service_matmul_call import OperandCall, v41_linear_op


def copies(target,path):
    """Only the K/V columns of a packed projection are replicated."""
    if target is None or not path.endswith('.qkv_proj'):
        return None
    from .declarations import kv_partition
    g=target.geometry
    part=kv_partition(g['num_attention_heads'],g['num_key_value_heads'],len(target.tp),target.member)
    return part if len(part['replicas'])>1 else None


def kv_digest(x,part,dim):
    from .paged import digest
    q,k=part['q']*dim,part['kv']*dim
    if x.ndim==3 and x.shape[-1]==2:
        x=x.transpose(1,2)
    require(x.ndim in (1,2,3) and x.shape[-1]==q+2*k,'QKV_REPLICA_SHAPE')
    # Materialize the logical ND view before slicing, including device NZ weights.
    return digest((x.detach().cpu()[...,q:],))


class WriteSet:
    """One native session across the local projection set. Legacy replay keeps its own undo."""
    def __init__(self,items,spec,restart,target=None):
        from .restart import RestartOperands
        self.spec=spec
        self.terminal=restart
        self.leases={p:(a5.StreamLease(m,spec) if restart and a5.floating(m) else
                        RestartOperands(m,spec,authorized=True,scope=items) if restart else
                        a5.FloatLease(m,spec) if a5.floating(m) else PersistentOperands(m,spec))
                     for p,m in items}
        self.restored=[]
        self.target=target
        self.replica={}
        if spec.mode=='weight_scale':
            for path,lease in self.leases.items():
                part=copies(target,path)
                if part:
                    dim=target.geometry['head_dim']
                    lease.scale_widths=(part['q']*dim,part['kv']*dim,part['kv']*dim)

    def witness(self,path,lease):
        part=copies(self.target,path)
        if part is None:
            return {}
        return {k:kv_digest(t,part,self.target.geometry['head_dim']) for k,t in lease.operands().items()}

    @property
    def started(self):
        return any(getattr(l,'started',False) for l in self.leases.values())

    @property
    def sealed(self):
        return [x for l in self.leases.values() for x in l.sealed]

    def install(self):
        if not self.terminal:
            for lease in self.leases.values():
                lease.prepare()
        for path,lease in self.leases.items():
            before={} if self.terminal else self.witness(path,lease)
            lease.install()
            if before:
                after=self.witness(path,lease)
                self.replica[path]={k:dict(before=h,installed=after[k]) for k,h in before.items()}

    def reloaded(self):
        return [dict(row,path=p) for p,lease in self.leases.items() for row in lease.reloaded()]

    def restore(self):
        for p,lease in reversed(self.leases.items()):
            fields=tuple(lease.operands())[:len(lease.changes)] if hasattr(lease,'operands') else ()
            lease.restore()
            for k,row in zip(reversed(fields),lease.restored,strict=True):
                self.restored.append(dict(row,path=p,field=k))
        # Never insert a collective in a partial rollback. Compare each local
        # restoration to the original K/V digest agreed at the actual reader.
        for path,expected in self.replica.items():
            restored=self.witness(path,self.leases[path])
            require(all(restored[k]==v['before'] for k,v in expected.items()),'QKV_REPLICA_RESTORE')
            for row in self.restored:
                if row['path']==path:
                    k=row['field']
                    row['replica']=dict(expected[k],restored=restored[k])


def private_previous(x,spans):
    from ..quant_squeeze import validate_spans
    require(x.ndim==2 and x.dtype==torch.bfloat16,'BF16_LAYOUT')
    validate_spans(spans,len(x))
    y=x.clone()
    count=0
    for s in spans:
        if s.stop-s.start>=2:
            y[s.stop-1].copy_(x[s.stop-2])
            count+=1
    return y,count


class Projections:
    def projection_hooks(self):
        from .linear import match_dynamic
        dynamic=self.module.dynamic
        if dynamic:
            self.a5_producer=None
            if a5.floating(self.items[0][1]):
                self.a5_producer=a5.producer(a5.fmt(self.items[0][1]))
            self._bind(self.ops,self.a5_producer or 'npu_dynamic_quant',self.quantize)
            self._bind(self.ops,'npu_quant_matmul',self.product)
        if self.spec.mode=='full_k_cancellation':
            self.matmul_op=v41_linear_op(self.items[0][1])
            require(self.matmul_op is not None,'MATMUL_READER')
        targets={}
        for path,module in self.items:
            obj=match_dynamic(module,dynamic)
            targets.setdefault(obj,{})[module]=path
        for method,paths in targets.items():
            self._bind(method,'apply',partial(self.linear_apply,paths))
        if not dynamic and self.spec.mode in ('previous',*FLOAT_COMPUTE):
            self.residual=None
            self.gated_paths=set()
            for path,m in self.items:
                if path.endswith('.qkv_proj'):
                    parent=self.runner.model.get_submodule(path.rsplit('.',1)[0])
                    if getattr(parent,'output_gate_proj',None) is None:
                        continue
                    self.gated_paths.add(path)
                    self._bind(parent.output_gate_proj,'forward',self.sibling)
                    block=self.runner.model.get_submodule(path.rsplit('.',2)[0])
                    self._bind(block.input_layernorm,'forward',self.residual_input)
                    self._bind(block.post_attention_layernorm,'forward',self.residual_operand)
                    self._bind(block.pre_feedforward_layernorm,'forward',self.residual_read)

    def residual_input(self,base,x,*args,**kwargs):
        if self.active():
            require(self.residual is None,'BF16_RESIDUAL_OVERLAP')
            self.residual=(x,x.clone())
        return base(x,*args,**kwargs)

    def residual_operand(self,base,x,*args,**kwargs):
        y=base(x,*args,**kwargs)
        if self.active():
            x,original=self.residual
            require(torch.equal(x,original) and self.source is None,'BF16_RESIDUAL_INPUT')
            self.residual=original+y
        return y

    def residual_read(self,base,x,*args,**kwargs):
        if self.active():
            require(recomputed(x,self.residual),'BF16_RESIDUAL_READ')
            self.counts['unchanged_residual_inputs']+=1
            self.residual=None
        return base(x,*args,**kwargs)

    def sibling(self,base,x,*args,**kwargs):
        if self.active():
            require(self.source is not None and same(x,self.source[0])
                    and torch.equal(x,self.source[1]),'BF16_SIBLING')
            self.counts['unchanged_gate_inputs']+=1
            self.source=None
        return base(x,*args,**kwargs)

    def linear_apply(self,paths,base,layer,x,*args,**kwargs):
        if not self.active() or layer not in paths:
            return base(layer,x,*args,**kwargs)
        p=paths[layer]
        spans=None
        def inputs():
            nonlocal spans
            require(self.reader is None and isinstance(x,torch.Tensor) and x.ndim==2,'LINEAR_REENTRY')
            spans=self.spans(len(x))
            return p,tuple(x.shape),str(x.dtype)
        part=copies(self.module,p) if self.module.dynamic else None
        if part:
            from vllm.distributed.parallel_state import get_tp_group
            from .paged import head_copies
            group=get_tp_group()
            consensus(group,inputs,'QKV_REPLICA_INPUTS')
        else:
            inputs()
        if self.module.dynamic:
            self.reader=(p,layer,x,spans)
            self.replica_read=None
            try:
                out=base(layer,x,*args,**kwargs)
                def proof():
                    require(self.reader is None and self.pending is None,'LINEAR_UNCONSUMED')
                    if part:
                        require(self.replica_read is not None,'QKV_REPLICA_READER')
                        return self.replica_read
                if part:
                    # Vote at apply exit, also when a producer or consumer
                    # declined the operation. Never block inside a conditional QMM.
                    head_copies(consensus(group,proof,'QKV_REPLICA_OUTPUT',equal=False),part)
                    self.counts['agreed']+=1
                else:
                    proof()
                return out
            finally:
                self.reader=self.pending=None
        if self.spec.mode in FLOAT_COMPUTE:
            from ..service_projection import linear_compute
            # A row-parallel layer may defer its stored bias until after the sum.
            bias=args[0] if args else kwargs.get('bias')
            if p in self.gated_paths:
                require(self.source is None,'BF16_GATE_MISSING')
                self.source=(x,x.clone())
            native=base(layer,x,*args,**kwargs)
            out,detail=linear_compute(native,x,layer.weight,spans,self.spec.mode,bias=bias)
            self.details['compute']=detail
            self.record(p,detail['changed_elements']>0,unchanged_inputs=1)
            return out
        if self.spec.mode=='previous':
            original=x.clone()
            private,n=private_previous(x,spans)
            if p in self.gated_paths:
                require(self.source is None,'BF16_GATE_MISSING')
                self.source=(x,original)
            out=base(layer,private,*args,**kwargs)
            require(not same(private,x) and torch.equal(x,original),'BF16_SOURCE')
            self.record(p,n>0,unchanged_inputs=1,pairs=n)
            return out
        op=self.matmul_op
        require(op is not None and self.spec.mode=='full_k_cancellation','MATMUL_READER')
        valid=tuple(range(len(x))) if sum(s.stop-s.start for s in spans)==len(x) else ()
        mode=OperandCall(x,layer.weight,valid=valid,gain=self.spec.gain,op=op)
        with mode:
            result=base(layer,x,*args,**kwargs)
        read=mode.confirm(result)
        if read:
            self.details['matmul']=read
            self.record(p,operand_reads=1)
        else:
            self.stats.record('PADDED_ROWS')
        return result

    def quantize(self,base,x,*args,**kwargs):
        produced=base(x,*args,**kwargs)
        if self.active() and self.reader is not None:
            if self.a5_producer:
                require(self.pending is None and same(x,self.reader[2]) and len(produced)==2,
                        'A5_DQ_PRODUCER')
                self.pending=produced
                return produced
            require(not args and not any(v is not None for k,v in kwargs.items() if k!='dst_type')
                    and self.pending is None and same(x,self.reader[2]),'LINEAR_PRODUCER')
            if self.spec.mode=='input_fp16_cast':
                self.requantize=partial(self._encode_rows,**kwargs)
            self.pending=produced
        return produced

    def product(self,base,*args,**kwargs):
        if not self.active() or self.reader is None:
            return base(*args,**kwargs)
        path,layer,x,spans=self.reader
        require(self.pending is not None,'LINEAR_PACKET')
        read=None
        if not self.a5_producer and self.history:
            if self.history.positions is None:
                self.history.prepare(self.batch,self.frame[0],spans,_stream())
            read=self.history.plan(path,kwargs['pertoken_scale'],spans,_stream())
        lease=self.persistent.leases[path] if self.persistent else None
        part=copies(self.module,path)
        def consumer(*a,**kw):
            from .paged import digest
            q=a[0] if a else kw['x1']
            n=spans[-1].stop
            packet=digest((q[:n],kw['pertoken_scale'][:n]))
            installed=self.persistent.replica.get(path,{}) if self.persistent else {}
            output=base(*a,**kw)
            kv=kv_digest(output[:n],part,self.g['head_dim'])
            # Only structural fields and replicated persistent parameters vote.
            # Activation digests remain local provenance, including quantized inputs.
            scale=kw['pertoken_scale'][:n]
            require(bool(torch.isfinite(output[:n]).all()) and bool(torch.isfinite(scale.float()).all()),
                    'QKV_REPLICA_FINITE')
            layout=tuple((tuple(t.shape),str(t.dtype)) for t in (q[:n],scale,output[:n]))
            self.replica_read=(path,self.spec.mode,n,layout,
                  tuple((k,d['before'],d['installed']) for k,d in installed.items()))
            self.details[path]=dict(heads=part,packet=packet,kv_output=kv,fields=installed)
            return output

        if self.a5_producer:
            return a5.consume(self,path,layer,x,spans,consumer if part else base,args,kwargs,lease)
        result=invoke_qmm(consumer if part else base,args,kwargs,module=layer,source=x,produced=self.pending,spans=spans,
                          spec=self.spec,stats=self.stats,scale_read=read,persistent=lease,
                          requantize=getattr(self,'requantize',None))
        if self.spec.mode in COMPUTE_MODES:
            self.details['compute']=self.stats.history[-1]['metrics']
        self.completed+=1
        self.per_path[path]+=1
        self.pending=self.reader=None
        return result
