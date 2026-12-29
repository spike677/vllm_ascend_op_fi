"""Qwen4 routed-expert reads on the reviewed AllGather W4A8 path.

The schedule and the actual dispatcher must agree before a consumer is
reached. No new collective or layer replay. Persistent
writes belong to the drained snapshot journal. Quantization
inside the fused activation is opaque. Its exposed result is the next
operator's input, not evidence about the intermediate rounding algorithm.
"""
from collections import Counter
from dataclasses import replace
from functools import partial
import sys
import threading

import torch

from .quant import same
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import SqueezeV2
from .service_moe import PREFIX
from .service_projection_events import require
from .service_expert_packets import RoutedBatch, Emission
from .service_projection_plan import UNITS
from .service_projection_grouped import RoutedRows, ScaleRead
from .service_qsa_input import _stream
from .service_reader_bindings import GMM, GMM_GATE


class ExpertCall:
    """Lifetime of one routed-experts invocation and its two physical reads."""
    def __init__(self, site, arg, method, spans, spec, stream):
        require(arg.layer is site.module and method is site.scheme
                and arg.topk_ids.ndim == 2 and arg.topk_ids.shape[1] == site.k
                and arg.hidden_states.shape == (len(arg.topk_ids),site.hidden)
                and not arg.routing.apply_router_weight_on_input and not arg.routing.global_redundant_expert_num
                and arg.routing.expert_map is None, 'GROUP_ROUTE')
        self.site,self.arg,self.spans,self.spec,self.stream=site,arg,spans,spec,stream
        self.phase='dispatch'
        self.events=[]
        self.reader=None
        self.production=UNITS.get(spec.mode)=='producer'
        self.issue=self.batch=None
        self.packet=self.rows=self.returned=self.metadata=self.mlp=None

    def dispatched(self, token, out):
        require(self.phase=='dispatch' and token.routing is self.arg.routing
                and same(token.topk_ids,self.arg.topk_ids)
                and same(token.topk_weights,self.arg.topk_weights)
                and same(token.hidden_states,self.arg.hidden_states)
                and out.group_list_type==1,'GROUP_DISPATCH')
        self.metadata=out.combine_metadata
        require(same(self.metadata.topk_weights,token.topk_weights),'GROUP_PROBABILITY')
        rows=RoutedRows.from_dispatch(self.arg.topk_ids,token.topk_ids,
                  self.metadata.expanded_row_idx,out.group_list,self.spans,
                  experts=self.site.experts,local_start=0)
        require(rows.total==len(out.hidden_states)==token.topk_ids.numel() and
                len(rows.indices)==rows.source_rows*self.site.k,'GROUP_DOMAIN')
        self.rows=rows
        if self.production or self.spec.mode=='previous':
            self.batch=RoutedBatch.from_rows(rows,self.spans,len(token.topk_ids))
        if self.production and out.dynamic_scale is not None:
            # W4 dispatch quantizes the router input inside init_routing.
            # A packet prepared upstream is outside this production contract.
            require(token.routing.pertoken_scale is None and
                    token.hidden_states.dtype in (torch.float16,torch.bfloat16,torch.float32),
                    'GROUP_ALREADY_QUANTIZED')
            self.issue=Emission(self.batch,self.spec,token.hidden_states,
                                (out.hidden_states,out.dynamic_scale),before_dispatch=True)
            codes,scales=self.issue.pair
            out=replace(out,hidden_states=codes,dynamic_scale=scales)
        self.hidden=out.hidden_states
        self.dynamic=out.dynamic_scale
        self.phase='mlp'
        return out

    def compute(self, mlp, scheme):
        require(self.phase=='mlp' and scheme is self.site.scheme and mlp.layer is self.site.module
                and mlp.group_list_type==1 and same(mlp.hidden_states,self.hidden)
                and mlp.dynamic_scale is self.dynamic and mlp.lora_context is None,
                'GROUP_MLP')
        self.rows.check(mlp.group_list)
        self.mlp=mlp
        self.phase='w13' if self.dynamic is not None else 'dynamic'
        if self.dynamic is not None:
            self.packet=(self.hidden,self.dynamic)

    def quantized(self, source, result):
        require(self.phase=='dynamic' and same(source,self.hidden)
                and source.dtype in (torch.float32,torch.bfloat16,torch.float16),'GROUP_DYNAMIC')
        if self.production:
            self.issue=Emission(self.batch,self.spec,source,result,before_dispatch=False)
            result=self.issue.pair
        self.packet=result
        self.phase='w13'
        return result

    def activate(self, base, mlp, hidden, scheme):
        require(self.phase=='activation' and mlp is self.mlp and scheme is self.site.scheme
                and same(hidden,self.gate_output), 'GROUP_GATE_CONSUMER')
        self.activated=base(mlp,hidden,scheme)
        self.phase='act_quant'
        return self.activated

    def activation(self, mlp, source, result):
        require(self.phase=='act_quant' and mlp is self.mlp and same(source,self.activated) and
                source.shape==(self.rows.total,self.site.local),'GROUP_ACTIVATION')
        if self.production:
            self.issue=Emission(self.batch,self.spec,source,result,before_dispatch=False)
            result=self.issue.pair
        self.packet=result
        self.phase='w2'
        return result

    def read(self, op, args, kwargs, fused, current_stream):
        role=self.phase
        require(role in ('w13','w2') and (not fused or role=='w13'), 'GROUP_ORDER')
        reader=ScaleRead(self.rows,self.spec,self.site.module,role,self.packet,self.stream,
                         batch=self.batch,emission=self.issue,
                         terminal=role=='w2' and self.site.fused,
                         opaque=self.production and role=='w2' and self.site.fused)
        self.reader=reader
        result,record=reader.invoke(op,args,kwargs,fused=fused,current_stream=current_stream)
        self.events.append(record)
        self.packet=self.issue=None
        if role=='w13':
            if fused:
                codes,scale=result
                require(codes.shape==(self.rows.total,self.site.local),'GROUP_FUSED_RESULT')
                self.packet=(codes,scale)
                self.phase='w2'
            else:
                require(len(result)==1 and result[0].shape==(self.rows.total,self.site.local*2),
                        'GROUP_GATE_RESULT')
                self.gate_output=result[0]
                self.phase='activation'
        else:
            require(len(result)==1 and result[0].shape==(self.rows.total,self.site.hidden)
                    and result[0].dtype==torch.bfloat16,'GROUP_PROJECTED')
            self.returned=result[0]
            self.phase='projected'
        return result

    def finish_mlp(self,output):
        require(self.phase=='projected' and same(output,self.returned),'GROUP_MLP_RETURN')
        self.phase='combine'

    def combine(self,value,metadata):
        require(self.phase=='combine' and same(value,self.returned)
                and metadata is self.metadata,'GROUP_COMBINE')
        self.phase='combining'

    def combined(self,output):
        require(self.phase=='combining' and output.shape==(len(self.arg.topk_ids),self.site.hidden)
                and output.dtype==torch.bfloat16,'GROUP_UNPERMUTE')
        self.finished=output
        self.phase='done'

    def finish(self,output):
        require(self.phase=='done' and same(output.routed_out,self.finished)
                and [x['role']for x in self.events]==['w13','w2'],'GROUP_FINAL')
        return self.events


class GroupedSession(SqueezeV2):
    joins_dummy = True
    def __init__(self, runner, target, ops, spec, *, measure):
        inv=target.inventory
        require(inv.runner is runner and inv.ops is ops and not measure
                and UNITS.get(spec.mode) in ('producer','borrowed_input','consumer_scale','persistent_scale')
                and inv.targets[target.scope.name] is target,'GROUP_SESSION')
        self._init_schedule(runner,target,ops,spec,measure)
        self.inv=inv
        self.call=None
        self.failures=0
        self.reads=Counter()
        self.changes=Counter()
        self.changed_codes=Counter()
        self.changed_scales=Counter()
        self.present={}
        self.omitted=Counter()
        self.multi=Counter()
        self.sizes=Counter()
        self.events=Counter()
        self.layers=set()
        self.active=False
        self.recovery_required=False

    def attach(self):
        require(not self.pins and not self.steps, 'GROUP_ATTACHED')
        self.inv.current(self.module.scope)
        self.comm_module=sys.modules[PREFIX+'moe_comm_method']
        try:
            for obj,key,wrapper in (
                    (self.runner,'execute_model',self.execute),
                    (self.runner,'prepare_inputs',self.prepare),
                    (self.comm_module,'apply_moe_mlp',self.compute),
                    (self.ops,'npu_dynamic_quant',self.dq),
                    (self.ops,GMM,partial(self.read,False))):
                self._bind(obj,key,wrapper)
            if any(not site.fused for site in self.inv.layers):
                self._bind(sys.modules[PREFIX+'moe_mlp'],'_unified_apply_activation',self.activate)
            if any(site.fused for site in self.inv.layers):
                self._bind(torch.ops._C_ascend,GMM_GATE,partial(self.read,True))
            for comm in {id(s.comm):s.comm for s in self.inv.layers}.values():
                self._bind(comm,'fused_experts',partial(self.experts,comm))
            for obj in {id(s.comm.token_dispatcher):s.comm.token_dispatcher for s in self.inv.layers}.values():
                self._bind(obj,'token_dispatch',partial(self.dispatch,obj))
                self._bind(obj,'token_combine',partial(self.combine,obj))
            for obj in {id(s.scheme):s.scheme for s in self.inv.layers if not s.fused}.values():
                self._bind(obj,'apply_act_quant',self.activation)
        except Exception:
            self.detach()
            raise

    def detach(self):
        require(self.call is None and not self.active and not self.recovery_required, 'GROUP_NOT_IDLE')
        super().detach()

    def execute(self,base,scheduler_output,*args,**kwargs):
        require(not self.active and self.frame is self.thread is self.call is None,'GROUP_OVERLAP')
        self.active=True
        self.thread=threading.get_ident()
        self.layers.clear()
        try:
            self.inv.current(self.module.scope)
            require(all(getattr(o,k) is w for o,k,w,_,_ in self.pins),'GROUP_REPLACED')
            result=base(scheduler_output,*args,**kwargs)
            if self.frame is not None:
                require(self.layers==self.inv.paths,'GROUP_UNOBSERVED')
                self.completed+=1
            return result
        except Exception as exc:
            self.first_failure=self.first_failure or str(exc)[:180]
            self.failures+=1
            raise
        finally:
            self.thread=self.frame=self.call=None
            self.active=False

    def experts(self,comm,base,*args,**kwargs):
        if self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        arg=kwargs.get('fused_experts_input')
        site=self.inv.objects.get(id(getattr(arg,'layer',None)))
        if site is None:
            return base(*args,**kwargs)
        ctx=self.comm_module._EXTRA_CTX
        require(not args and self.call is None and self.frame is not None and not ctx.in_profile_run
                and ctx.moe_comm_method is comm is site.comm and site.path not in self.layers,
                'GROUP_CONTEXT')
        spans=local_spans(*self.frame,len(arg.topk_ids))
        step=ExpertCall(site,arg,kwargs['quant_method'],spans,self.spec,_stream())
        self.call=step
        try:
            result=base(*args,**kwargs)
            events=step.finish(result)
            self.layers.add(site.path)
            for event in events:
                name=site.path+'.'+event['role']
                self.reads[name]+=1
                self.changes[name]+=event['changed']
                self.present.setdefault(name,set()).update(e for _,_,e in step.rows.owners)
                self.changed_codes[name]+=event.get('codes',0)
                self.changed_scales[name]+=event.get('scales',0)
                self.events['eligible']+=event.get('eligible',0)
                self.events['restored']+=event.get('restored',0)
                if event.get('reason'):
                    self.omitted[event['reason']]+=1
                if len(spans)>1:
                    self.multi[name]+=event['changed']
                self.sizes[len(spans)]+=1
                if 'restored_packet_bytes' in event:
                    self.events['borrowed_w2']+=1
                    self.events['restored_w2_bytes']+=event['restored_packet_bytes']
                    self.events['restored_w2_rows']+=event['restored']
                if 'private_code_bytes' in event:
                    self.events['private_codes']+=1
                    self.events['private_code_bytes']+=event['private_code_bytes']
                    self.events['private_post_changed']+=int(event['private_code_changed'])
                self.events['valid']+=event['valid']
                self.events['changed']+=event['changed']
                self.events['skipped_slots']+=event['skipped']
                self.events['hits']+=int(event['changed']>0)
                self.events['intact_pairs']+=int(event['source_intact'])
                self.events['fused' if event['fused'] else event['role']]+=1
            self.events['combined']+=1
            return result
        finally:
            self.call=None

    def current(self):
        return self.call if self.thread==threading.get_ident() else None

    def dispatch(self,obj,base,*args,**kw):
        step=self.current()
        out=base(*args,**kw)
        if step is not None:
            require(not args and step.site.comm.token_dispatcher is obj,'GROUP_DISPATCHER')
            out=step.dispatched(kw['token_dispatch_input'],out)
        return out

    def compute(self,base,*args,**kw):
        step=self.current()
        if step is not None:
            require(len(args)==2 and not kw,'GROUP_CALL_SIGNATURE')
            step.compute(*args)
        result=base(*args,**kw)
        if step is not None:
            step.finish_mlp(result[0])
        return result

    def dq(self,base,x,*args,**kwargs):
        step=self.current()
        pair=base(x,*args,**kwargs)
        if step is not None and step.phase=='dynamic':
            require(not args and kwargs=={'dst_type':torch.int8},'GROUP_DYNAMIC_ARGS')
            pair=step.quantized(x,pair)
        return pair

    def activate(self,base,*args,**kwargs):
        step=self.current()
        if step is None:
            return base(*args,**kwargs)
        require(len(args)==3 and not kwargs,'GROUP_UNFUSED_ARGS')
        return step.activate(base,*args)

    def activation(self,base,*args,**kwargs):
        out=base(*args,**kwargs)
        step=self.current()
        if step is not None:
            require(len(args)==2 and not kwargs,'GROUP_ACT_ARGS')
            out=step.activation(*args,out)
        return out

    def read(self,fused,base,*args,**kwargs):
        step=self.current()
        if step is None:
            return base(*args,**kwargs)
        require(fused==(step.phase=='w13' and step.site.fused),'GROUP_DISPATCH_DRIFT')
        try:
            if step.spec.mode=='weight_scale':
                self.persistent.reader(step.site.path,step.site.module)
                self.persistent.pair.verify()
            out=step.read(base,args,kwargs,fused,_stream)
            if step.spec.mode=='weight_scale':
                self.persistent.pair.verify()
            return out
        finally:
            if step.reader is not None and step.reader.unverified:
                self.recovery_required=True

    def combine(self,obj,base,*args,**kw):
        step=self.current()
        if step is not None:
            require(not args and step.site.comm.token_dispatcher is obj,'GROUP_DISPATCHER')
            step.combine(kw['hidden_states'],kw['combine_metadata'])
        result=base(*args,**kw)
        if step is not None:
            step.combined(result)
        return result

    def report(self):
        reads=self.reads.total()
        hits=self.events['hits']
        return dict(ticket=self.module.scope.ticket,first_failure=self.first_failure,
                    steps=self.steps,completed_steps=self.completed,open_step=self.active,
                    recovery_required=self.recovery_required,pins=len(self.pins),rejected=0,
                    idle=not self.pins and self.thread is self.frame is self.call is None and not self.active,
                    attempts=dict(attempts=reads+self.failures,consumed=reads,hits=hits,
                                  skips=reads-hits,failed=self.failures),
                    unobserved=sorted(self.inv.edges-self.reads.keys()),readers=reads,
                    physical_reads=dict(self.reads),changed_rows=dict(self.changes),
                    multi_changed_rows=dict(self.multi),members=dict(self.sizes),
                    changed_codes=dict(self.changed_codes), changed_scales=dict(self.changed_scales),
                    expert_ids={k:sorted(v) for k,v in self.present.items()}, omitted=dict(self.omitted),
                    events=dict(self.events))
