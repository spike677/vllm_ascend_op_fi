"""Full local K on live rows of V4.1 wo_b followed by the original TP and HC."""
from collections import Counter
import threading

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require
from .service_matmul_call import OperandCall, v41_linear_op
from .service_matmul_reduce import ReduceRead, HCRead
from .service_matmul_site import ownership
from .service_reduction import TransientHead
from .service_v41_text import first_decoder


def projection_metadata(attn, args):
    if args:
        metadata, = args
        return metadata
    # V2 omits metadata at the output edge. Resolve the same per-layer view
    # as AscendDSAV41Impl.forward, never infer active rows from padded shapes.
    from vllm.forward_context import get_forward_context
    return attn.v41_impl._get_layer_metadata(get_forward_context().attn_metadata)


def valid_rows(frame, metadata, output, hidden_states, projected):
    n = int(metadata.swa.num_actual_tokens)
    physical = len(hidden_states)
    spans = local_spans(*frame,physical)
    require(0 < n <= physical == len(projected) and len(output) in (n,physical)
            and sum(s.stop-s.start for s in spans) == n
            and projected.ndim==2 and projected.dtype==torch.bfloat16,
            'RANGE_ROW_LAYOUT')
    return spans, n


def schema(op):
    s = op._schema
    args = s.arguments
    require(s.name=='vllm::unquantized_gemm' and not s.overload_name
            and [a.name for a in args]==['x','weight','bias']
            and [str(a.type) for a in args]==['Tensor','Tensor','Optional[Tensor]']
            and all(a.alias_info is None for a in args)
            and args[2].has_default_value() and args[2].default_value is None
            and len(s.returns)==1 and str(s.returns[0].type)=='Tensor'
            and s.returns[0].alias_info is None, 'RANGE_LINEAR_SCHEMA')


class V41Range(SqueezeV1):
    model = 'v41'
    operands = staticmethod(TransientHead.operands)

    def __init__(self, runner, module, ops, spec, *, measure=False):
        from vllm.distributed.parallel_state import get_tp_group
        self._init_schedule(runner,module,ops,spec,measure)
        self.path, self.layer = first_decoder(runner)
        self.attn = self.layer.self_attn
        self.impl = self.attn.v41_impl
        self.dsa = self.attn.dsa_attn.dsa_attn.impl
        self.group = get_tp_group()
        self.members = tuple(self.group.ranks)
        self.member = self.group.rank_in_group
        self.group_name = self.group.unique_name
        self.method = module.quant_method
        self.weight = module.weight
        self.before = self.operands(module)
        self.owner = ownership(self.members,self.member,self.weight.shape[1],self.attn.n_heads)
        self.linear = v41_linear_op(module)
        require(self.linear is not None,'RANGE_ROW_GEMM')
        schema(self.linear)
        self.reduce = torch.ops.vllm.all_reduce.default
        self.hc = torch.ops._C_ascend.npu_hc_post.default
        self.totals = Counter(operand_reads=0, received_rows=0, joined=0, in_place=0)
        require(self.bound(),'RANGE_BINDING')

    def bound(self):
        from vllm.distributed.parallel_state import get_tp_group
        return (get_tp_group() is self.group and tuple(self.group.ranks)==self.members
                and self.group.rank_in_group==self.member and self.group.unique_name==self.group_name
                and self.group.use_custom_op_call and not self.layer.use_sequence_parallel
                and self.runner.model.get_submodule(self.path) is self.layer
                and self.layer.self_attn is self.attn and self.attn.v41_impl is self.impl
                and self.attn.dsa_attn.dsa_attn.impl is self.dsa
                and self.module is self.attn.wo_b is self.dsa.wo_b
                and self.module.weight is self.weight and self.module.quant_method is self.method
                and self.operands(self.module)==self.before and self.module.custom_op is None
                and self.module.tp_size==len(self.members) and self.module.tp_rank==self.member
                and self.module.input_is_parallel and self.module.reduce_results
                and not self.module.return_bias and self.module.bias is None)

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'RANGE_ROW_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'_prepare_inputs',self.prepare)
            self._bind(self.impl,'_project_output',self.project)
            self._bind(self.method,'apply',self.apply)
            self._bind(self.layer,'hc_post',self.post)
        except Exception:
            self.detach()
            raise

    def rejected_step(self, exc):
        self.first_failure = self.first_failure or str(exc)[:148] or type(exc).__name__
        self.stats.record('FAILED',error=self.first_failure)
        self.pending = None

    def project(self,base,attn,output,hidden_states,*context,projected):
        if self.thread!=threading.get_ident() or self.frame is None:
            return base(attn,output,hidden_states,*context,projected=projected)
        try:
            require(self.pending is None and not self.first_failure and self.bound()
                    and attn is self.attn,'RANGE_ROW_ACTIVE')
            metadata = projection_metadata(attn, context)
            spans, n = valid_rows(self.frame,metadata,output,hidden_states,projected)
            key = (str(len(spans)) if len(spans)<=8 else '9+')+('-single' if n==len(spans) else '-multi')
            watch = ReduceRead(projected,self.group_name,reduce_op=self.reduce,
                               sample=self.measure and key not in self.examples)
            self.pending = (watch,spans,n,key)
        except Exception as exc:
            # No substitution. Still call the original collective once.
            self.rejected_step(exc)
            return base(attn,output,hidden_states,*context,projected=projected)
        with watch:
            result = base(attn,output,hidden_states,*context,projected=projected)
        if not same(result,projected):
            watch.fail(ValueError('RANGE_PROJECTED_RESULT'))
        return result

    def apply(self,base,layer,x,bias=None):
        if self.thread!=threading.get_ident() or self.pending is None or layer is not self.module:
            return base(layer,x,bias=bias)
        watch,spans,_,_ = self.pending
        try:
            require(not watch.failure and watch.call is None and bias is None and self.bound()
                    and x.shape==(len(watch.projected),self.weight.shape[1]), 'RANGE_ROW_OPERANDS')
            valid = tuple(i for s in spans for i in range(s.start,s.stop))
            watch.call = OperandCall(x,self.weight,valid=valid,gain=self.spec.gain,op=self.linear)
        except Exception as exc:
            watch.fail(exc)
            return base(layer,x,bias=bias)
        with watch.call:
            local = base(layer,x,bias=bias)
        if not same(local,watch.call.local):
            watch.fail(ValueError('RANGE_ROW_LINEAR_OUTPUT'))
        return local

    def post(self,base,x,residual,post,comb):
        if self.thread!=threading.get_ident() or self.pending is None:
            return base(x,residual,post,comb)
        watch,spans,n,key = self.pending
        try:
            facts = watch.received(x)
        except Exception as exc:
            self.rejected_step(exc)
            return base(x,residual,post,comb)
        with HCRead(self.hc,x,watch.after) as tap:
            out = base(x,residual,post,comb)
        try:
            tap.verify(out)
            require(self.bound(),'RANGE_ROW_CHANGED')
            self.trace.update(repr([(s.sequence,s.start,s.stop) for s in spans]).encode())
            for field in ('local','received'):
                for kind in ('positive_inf','negative_inf','nan','nonfinite','zeros','finite_nonzero'):
                    self.totals[field+'_'+kind] += facts[field][kind]
            self.totals.update(operand_reads=1,received_rows=n,joined=1,in_place=int(facts['in_place']))
            self.padding += len(watch.projected)-n
            self.batches[key] += 1
            self.completed += len(spans)
            if watch.sample:
                facts.update(hc=str(self.hc), spans=[[s.start,s.stop] for s in spans])
                self.examples[key] = dict(step=self.steps,read=facts)
            self.stats.record('CHANGED')
        except Exception as exc:
            self.rejected_step(exc)
        finally:
            self.pending = None
        return out

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    cancellation=dict(owner=self.owner,member=self.member,members=list(self.members),
                                      group_name=self.group_name,local_k=self.weight.shape[1],
                                      accumulator_proven=False,output_replaced=False,**self.totals))
