"""Dedicated Qwen4 MoE adapter at the reviewed non-SP AllGather edges.

Reuses the approved binding, local frame log and hook lifetime. Never adds
a collective, retries an operator, or substitutes an entire dispatch result.
"""
from functools import partial
import threading

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_expert_ownership import require
from .service_ep_frames import frame_for, RUNNER
from .service_ep_gather_step import schedule, _hash
from .service_ep_scale import local_extent,step_layout
from .service_ep_route import GatherRoute
from .service_ep_temporary import PacketSession, LayerSession
from fault_injection.b3.service_expert_binding import ROUTE_AXIS


def local_schedule(frame,runner,capacity):
    """One runner id is one generated sequence, not a multi-choice API id."""
    axis=[]
    facts=frame_for(frame,runner,capacity=capacity,axis=axis)
    n=facts['total']
    from fault_injection.b3.service_expert_join import valid_rows
    cfg=runner.vllm_config
    valid=valid_rows(facts)
    local_extent(cfg.scheduler_config.max_num_batched_tokens,cfg.parallel_config.tensor_parallel_size,
                 valid,n)
    if facts['dummy']:
        return facts,schedule(None,None,{},dummy=True,local=n)
    while frame:
        if frame.f_code.co_name=='execute_model' and frame.f_globals.get('__name__')==RUNNER and (
                frame.f_locals.get('self') is runner):
            batch=frame.f_locals['input_batch']
            require(batch.positions.ndim==1 and batch.positions.dtype in (torch.int32,torch.int64)
                    and len(batch.positions)>=valid,'EP_ROUTE_POSITION_AXIS')
            rows,=axis
            ids={rid:(key,0) for rid,key in zip(rows['request_ids'],facts['requests'],strict=True)}
            tokens=schedule(rows,batch.positions[:valid].detach().cpu().tolist(),ids,dummy=False,local=valid)
            tokens.extend([None]*(n-valid))
            return facts,tokens
        frame=frame.f_back
    raise ValueError('EP_ROUTE_RUNNER')


class GatherEdges:
    """One invocation of each real operator across selectors, W4 readers and merge.

    Layer-local methods are bound to a specific MLP. Each shared transport
    is wrapped once, no matter how many declared layers use the process group.
    Only a concrete adapter can choose an operand before the original call.
    """
    def _at_site(self,site,fn,base,*args,**kwargs):
        if self.thread==threading.get_ident() and self.site is not site:
            self.fail(ValueError('EP_ROUTE_FOREIGN_LAYER'))
            return base(*args,**kwargs)
        return self.observe(fn,base,*args,**kwargs)

    def bind_mlp(self,site,enter):
        mlp=self.inv.cache.model.get_submodule(self.inv.cache.prefix+'.'+str(site.layer)).mlp
        run=mlp.experts
        expert=site.module
        require(run.routed_experts is expert and run.is_internal_router and mlp.gate is run.gate
                and not run._megamoe_shared_expert_fused and run.routed_output_transform is None
                and run.routed_scaling_factor==1,'EP_ROUTE_TARGET')
        self._bind(mlp,'forward',enter)
        for name in ('_apply_router_linear','_compute_router_logits'):
            self._bind(run,name,partial(self._at_site,site,self.gate))
        self._bind(expert.router,'_compute_routing',partial(self._at_site,site,self.selector))
        self._bind(run,'_combine_shared_and_routed_output',partial(self._at_site,site,self.join))
        self._bind(run,'_maybe_reduce_final_output',partial(self._at_site,site,self.tail))
        if run._shared_gate_add_enabled:
            require(len(self.group['tp'])==1,'EP_ROUTE_GATE_BRANCH')
            self._bind(run.ascend_shared_experts,'_apply_output_gate',partial(self._at_site,site,self.gate_add))
        if len(self.group['tp'])==2:
            group=run.moe_config.tp_group
            require(tuple(group.ranks)==tuple(self.group['tp']) and group is not self.dp,'EP_ROUTE_TP_GROUP')
            if self.team is None:
                self.team=group
                self._bind(group,'all_reduce',partial(self.observe,self.reduce_tp))
            require(self.team is group,'EP_ROUTE_TP_REBOUND')
            if run._should_reduce_routed_before_combine():
                shared=run.ascend_shared_experts
                self._bind(shared,'_finalize_local_dp_output',partial(self._at_site,site,self.shared_finalize))
                if not self.shared_registered:
                    self._bind(group,'all_gather',partial(self.observe,self.shared_collect))
                    self.shared_registered=True
        return run

    def observe(self,fn,base,*args,**kw):
        # Pre-call checks may replace ONE argument only; post-call checks
        # never retry the kernel. A peer can already be inside the next RPC.
        if self.thread!=threading.get_ident() or self.first_failure:
            return base(*args,**kw)
        try:
            args,kw=self.before(fn,args,kw)
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        result=base(*args,**kw)
        if not self.first_failure:
            try:
                self.after(fn,base,args,kw,result)
            except Exception as exc:
                self.fail(exc)
        return result

    def gate(self,base,args,kw,out):
        require('gate' not in self.call and out.shape==(self.call['frame']['total'],self.site.experts)
                and out.dtype==torch.float32,'EP_ROUTE_GATE_PRODUCER')
        self.call.update(gate=out,method=base.__name__,initial=_hash(out))

    def before_return(self,fn,args,kw):
        t=self.call
        if fn==self.scatter:
            dim=args[1] if len(args)>1 else kw.get('dim',0)
            t['route'].before_scatter(self.dp,args[0] if args else kw['input_'],dim)
        elif fn==self.reduce_tp:
            self.reduce_tp(args,kw)
        elif fn==self.shared_finalize:
            self.shared_finalize(args,kw)
        elif fn==self.shared_collect:
            self.shared_collect(args,kw)
        return args,kw

    def after_return(self,fn,args,kw,out):
        t=self.call
        route=t['route']
        if fn==self.scatter:
            route.after_scatter(self.dp,out)
        elif fn==self.finalize:
            require(not args and 'final' not in t and kw['reduce_results'] is True and
                    same(kw['hidden_states'],route.call['combined']) and
                    same(out,route.call['receive'][:len(route.frame)]),'EP_ROUTE_FINALIZE')
            t['final']=out
        elif fn==self.join:
            self.join(args,kw,out)
        elif fn==self.gate_add:
            self.gate_add(args,kw,out)
        elif fn==self.tail:
            self.tail(args,kw,out)
        elif fn==self.shared_collect:
            require('shared_gathered' not in t,'EP_ROUTE_SHARED_DUPLICATE')
            t['shared_gathered']=out
        elif fn==self.shared_finalize:
            route.after_shared_gather(self.team,t['shared_gathered'],out)
        elif fn==self.reduce_tp:
            if 'routed_pre_sum' in route.record:
                route.after_routed_sum(self.team,out)
            else:
                require('reduced' not in t,'EP_ROUTE_SUM_DUPLICATE')
                t['reduced']=out
        else:
            raise ValueError('EP_ROUTE_UNKNOWN_EDGE')

    def shared_finalize(self,args,kw):
        t=self.call
        require(not kw and len(args)==2 and 'split' not in t,'EP_ROUTE_SPLIT')
        t['split']=args

    def shared_collect(self,args,kw):
        t=self.call
        value=args[0] if args else kw['input_']
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        local,metadata=t['split']
        require(same(local,value),'EP_ROUTE_SHARD_DRIFT')
        t['route'].before_shared_gather(self.moe,self.team,value,metadata,dim)

    def reduce_tp(self,args,kw):
        t=self.call
        value=args[0] if args else kw['input_']
        route=t['route']
        if self.moe._should_reduce_routed_before_combine():
            require('joined' not in t and same(t['final'],value),'EP_ROUTE_EARLY_SUM')
            route.before_routed_sum(self.team,value)
        else:
            require(same(t['joined'],value),'EP_ROUTE_LATE_SUM')
            route.before_tp_sum(self.team,shared=t['shared'],add_args=t['add'],
                                add_result=t['joined'] if self.moe._plain_tail_add else [t['joined']],
                                value=value,foreach=not self.moe._plain_tail_add)

    def gate_add(self,args,kw,out):
        if kw.get('routed_output') is None:
            return
        t=self.call
        value,ready=kw['routed_output']
        require(len(self.group['tp'])==1 and self.moe._shared_gate_add_enabled and
                'joined' not in t and ready is not None and same(t['final'],value)
                and out.shape==value.shape,'EP_ROUTE_GATE_ADD')
        t.update(reader=value,joined=out,method_add='shared_output_gate')

    def join(self,args,kw,out):
        t=self.call
        require(len(args)==2 and not kw and 'joined' not in t
                and not self.moe._shared_gate_add_enabled and type(self.moe._plain_tail_add) is bool,
                'EP_ROUTE_ADD')
        x,y=args
        early='routed_pre_sum' in t['route'].record
        require(same(y,t['route'].call['reduced'] if early else t['final'])
                and x.shape==y.shape==out.shape,'EP_ROUTE_RESIDUAL')
        plain=self.moe._plain_tail_add
        t.update(add=args if plain else ([x],[y]),reader=t['final'],joined=out,
                 method_add='add' if plain else 'foreach',shared=x)

    def tail(self,args,kw,out):
        t=self.call
        route=t['route']
        value=args[0] if args else kw['states']
        require('out' not in t and same(value,t['joined']),'EP_ROUTE_ADD_READER')
        if len(self.group['tp'])==1:
            require(same(out,value),'EP_ROUTE_SINGLE_TP')
        elif 'routed_pre_sum' in route.record:
            route.shared_join(self.moe,add_args=t['add'],reader=value,
                              add_result=t['joined'] if self.moe._plain_tail_add else [t['joined']],
                              foreach=not self.moe._plain_tail_add)
            require(same(out,value),'EP_ROUTE_TAIL_REDUCED')
        else:
            route.after_tp_sum(self.team,t['reduced'],out)
        t['out']=out


class RouteSession(GatherEdges,PacketSession):
    """The frame and placement belong to this activation, not to a request."""
    def __init__(self,runner,target,ops,spec,*,measure):
        inv=target.inventory
        name=target.scope.name
        require(name in (OVERFLOW_NAME,ROUTING_NAME) and spec==CONTRACTS[name] and not measure
                and inv.runner is runner and inv.ops is ops and inv.targets[name] is target and
                inv.placement and inv.identity['replica']['profile']=='q4','EP_ROUTE_SCOPE')
        self.setup(runner,target,ops,spec,measure)
        self.pages=self.epoch=self.route_observer=None
        self.local_tokens=None
        self.interruption=None

    def fail(self,exc):
        # Preserve the first observer failure without holding a traceback,
        # tensor, request or exception past the end of the MLP call.
        if self.first_failure is None:
            where=[]
            tb=exc.__traceback__
            while tb is not None:
                frame=tb.tb_frame
                module=frame.f_globals.get('__name__','')
                if module.startswith(('dcatpfi_tools.', 'fault_injection.b3.')):
                    where.append([module.rsplit('.',1)[-1],frame.f_code.co_name,tb.tb_lineno])
                tb=tb.tb_next
            route=(self.call or {}).get('route')
            self.interruption=dict(step=self.steps,phase=getattr(route,'phase','source_or_gather'),
                                   where=where[-6:],forward_returned=False)
        super().fail(exc)

    def run(self,base,*args,**kw):
        outer=not self.active and self.first_failure is None
        result=super().run(base,*args,**kw)
        if outer and self.interruption is not None:
            # Only a normal return through the outer guard establishes a
            # finished forward. A native exception never sets this flag.
            self.interruption['forward_returned']=True
        return result

    def report(self):
        row=super().report()
        if self.interruption is not None:
            row['route_failure']=dict(self.interruption,
                inactive=not self.active and self.call is None and self.thread is None
                         and self.persistent is None and self.pending is None)
        return row

    def source(self,frame):
        result,self.local_tokens=local_schedule(frame,self.runner,self.inv.identity['capacity'])
        return result

    def bind_layers(self):
        self.team=None
        self.shared_registered=False
        self.moe=self.bind_mlp(self.site,self.run)

    def gather(self,args,kw,out):
        value=args[0] if args else kw['input_']
        if value.ndim!=2 or value.shape[1]!=self.site.experts:
            return
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        require(dim==0 and 'gathered' not in self.call and 'gate' in self.call
                and len(value)>0,'EP_ROUTE_GATHER')
        step_layout(self.inv.identity,self.site,len(value),gathered=out)
        self.total+=len(out)
        # Read the published metadata only after the real gather has completed.
        proof=_hash(out)
        frames,_,_=self.pages.consume(self.steps,self.call['frame'],len(value))
        route=GatherRoute(self.inv.identity,self.site,self.extra,frames=frames,tokens=self.local_tokens,
                          extent=len(value),layer=self.site.layer,step=self.steps,name=self.module.scope.name,
                          operation=self.epoch)
        route.record.update(producer=self.call['method'],path=self.site.path)
        self.call.update(frames=frames,route=route,padded=value,gathered=out,prepared=proof)

    def selector(self,args,kw):
        t=self.call
        require(len(args)>=2 and 'router_logits' not in kw and _hash(t['gate'])==t['initial']
                and _hash(t['gathered'])==t['prepared'],'EP_ROUTE_SCORE_DRIFT')
        value=t['route'].scores(gate=t['gate'],padded=t['padded'],column=self.dp,gathered=t['gathered'],
                                selector=args[1],router=self.site.module.router)
        return (args[0],value,*args[2:]),kw

    def before(self,fn,args,kw):
        t=self.call
        if fn==self.selector:
            return self.selector(args,kw)
        if getattr(fn,'func',None)==self.gmm:
            require(not args,'EP_ROUTE_POSITIONAL')
            t['route'].projection_input(fn.args[0],kw)
        elif fn==self.combine:
            require(not args,'EP_ROUTE_COMBINE_ARGS')
            t['route'].combine_input(self.site.comm.token_dispatcher,kw['hidden_states'],kw['combine_metadata'])
        elif fn==self.unpermute:
            require(not args,'EP_ROUTE_UNPERMUTE_ARGS')
            kw=dict(kw,probs=t['route'].probabilities(kw))
        else:
            return self.before_return(fn,args,kw)
        return args,kw

    def after(self,fn,base,args,kw,out):
        t=self.call
        route=t.get('route')
        if fn==self.gate:
            self.gate(base,args,kw,out)
        elif fn==self.gather:
            self.gather(args,kw,out)
        elif fn==self.selector:
            weights,ids=out
            route.selected(args[1],weights,ids)
        elif fn==self.dispatch:
            require(not args,'EP_ROUTE_DISPATCH_ARGS')
            route.dispatch_output(self.site.comm.token_dispatcher,kw['token_dispatch_input'],out)
        elif getattr(fn,'func',None)==self.gmm:
            route.projection_output(fn.args[0],kw,out)
        elif fn==self.combine:
            route.combined(self.site.comm.token_dispatcher,kw,out)
        elif fn==self.unpermute:
            route.unpermuted(kw,out)
        else:
            self.after_return(fn,args,kw,out)

    def finish(self,out):
        self.check_pair()
        t=self.call
        route=t['route']
        require(same(out,t['out']) and out.shape==(route.local_rows,self.site.hidden),
                'EP_ROUTE_MLP_OUTPUT')
        route.record.update(mlp=_hash(out),local_join=t['method_add'])
        receipt=route.finish(t['final'],t['reader'])
        self.records.append(receipt)
        self.completed+=1
        self.local_tokens=None

class RouteLayers(LayerSession,RouteSession):
    """Reuse the step, reader and cleanup machinery with independent route decisions."""
    axis=ROUTE_AXIS
    route_receipts=True

    def bind_layers(self):
        self.team=None
        self.shared_registered=False
        self.targets=tuple(self.bind_mlp(site,partial(self.visit,i))
                           for i,site in enumerate(self.sites))

    def source(self,frame):
        self.moe=self.targets[self.cursor]
        require(self.moe.routed_experts is self.site.module and
                (self.team is None or (self.moe.moe_config.tp_group is self.team and
                 tuple(self.team.ranks)==tuple(self.group['tp']))) and
                self.pages is not None and self.pages.capacity==self.inv.identity['capacity'],
                'EP_ROUTE_LAYER_TARGET')
        return super().source(frame)
