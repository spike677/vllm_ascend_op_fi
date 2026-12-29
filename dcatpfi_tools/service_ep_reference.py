"""Observe actual V1 routed and shared readers in a single no-permit prefill.

The reader has no mutation interface. It reuses the DP2 reader checks for
dispatch, paired projections and inverse permutation. V1 has a common TP
input and a compact replay tail, unlike the two DP sources.
"""
from functools import partial
import sys
import threading
from types import SimpleNamespace

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_storage import split_inventory
from fault_injection.b3.service_moe import PREFIX, gather_for, owning_range, shape, sources
from fault_injection.b3.service_projection import require
from fault_injection.b3.service_shared_reference import SharedReference
from fault_injection.b3.service_v41_rows import QueryRows
from .service_ep_scale import GatherReads, GMM, GMM_GATE


class Trace(GatherReads):
    """One actual selector to dispatch to both projections to the local join."""
    def __init__(self, parent):
        self.parent=parent
        from fault_injection.b3.service_catalogue import CONTRACTS
        from fault_injection.b3.service_expert_binding import PERSISTENT
        self.spec=CONTRACTS[PERSISTENT[0]]  # callback arguments only, no change requested
        self.facts=[]
        self.failure=None
        self.rows=QueryRows(parent.runner,parent.inv.replay_plan)
        self.inventory=self.call=None
        self.sites={}
        self.modules={}
        self.versions={}

    def check(self,fn,*args):
        if self.failure is not None or self.parent.thread!=threading.get_ident():
            return
        try:
            fn(*args)
        except Exception as exc:
            why=str(exc)
            self.failure=dict(stage=getattr(fn,"func",fn).__name__,logical=self.parent.logical,
                              detail=why[:128] if isinstance(exc,ValueError) and
                              why.startswith(('GROUP_','EP_','MOE_','V1_','D032_','PROJECTION_'))
                              else type(exc).__name__)

    def stage(self):
        self.install(self.resolve())

    def resolve(self):
        p=self.parent
        inv=p.inv
        cache=inv.cache
        self.inventory=split_inventory(cache,inv.ops.get_npu_format)
        ep=inv.identity['ep']
        require(not self.inventory['unresolved'] and inv.identity['profile']=='v41-tp2-ep2'
                and ep==inv.identity['tp'] and len(ep)==2,'V1_EP_GROUP')
        self.extra=sys.modules[PREFIX+'moe_comm_method']._EXTRA_CTX
        cfg=p.runner.vllm_config.model_config.hf_text_config
        dispatchers={}
        for i,run in p.experts.items():
            pin=cache.pins['experts',i]
            mlp=cache.model.get_submodule(f'{cache.prefix}.{i}').mlp
            expert=run.routed_experts
            comm=gather_for(expert)
            d=comm.token_dispatcher
            self.versions.update(sources(mlp,'v41'))
            n,shared,width=shape(mlp)
            require(expert is pin.methods[0] and not shared and n==cfg.n_routed_experts
                    and not expert.global_redundant_expert_num and not expert.dynamic_eplb
                    and d.top_k==cfg.num_experts_per_tok,'V1_EP_BIND')
            start,stop=owning_range(mlp,d,len(ep),ep.index(p.rank))
            self.sites[i]=SimpleNamespace(module=expert,comm=comm,k=d.top_k,
                experts=n,local=cfg.moe_intermediate_size,hidden=width,start=start,stop=stop)
            self.modules[id(expert)]=i
            dispatchers[id(d)]=d
        require(len(self.modules)==len(self.sites)==len(p.experts)>0,'V1_EP_ALIAS')
        return dispatchers

    def install(self,dispatchers):
        p=self.parent
        def bind(obj,name,fn,*args):
            p._bind(obj,name,partial(self.intercept,partial(fn,*args)))
        for i,site in self.sites.items():
            bind(site.module,'_select_experts',self.selection,i)
        for d in dispatchers.values():
            bind(d,'token_dispatch',self.observed_dispatch,d)
            bind(d,'token_combine',self.combine)
        bind(torch.ops._C_ascend,GMM_GATE,self.gmm,True)
        bind(p.inv.ops,GMM,self.gmm,False)
        bind(p.inv.ops,'npu_moe_token_unpermute',self.unpermute)
        for comm in {id(s.comm):s.comm for s in self.sites.values()}.values():
            bind(comm,'finalize',self.finalized)

    def intercept(self,fn,base,*args,**kw):
        out=base(*args,**kw)
        if self.parent.logical is not None:
            self.check(fn,args,kw,out)
        return out

    def selection(self,i,args,kw,out):
        require(self.call is None,'V1_OVERLAPPED_SELECTION')
        site=self.site=self.sites[i]
        self.local=range(site.start,site.stop)
        weights,ids=out
        require(self.extra.moe_comm_method is site.comm and ids.shape==weights.shape
                and ids.ndim==2 and ids.shape[1]==site.k,'V1_ACTUAL_SELECTOR')
        spans=self.rows.spans(self.parent.frame,self.parent.logical,len(ids))
        require(spans[0].start==0 and spans[-1].stop==len(ids)
                and all(a.stop==b.start for a,b in zip(spans,spans[1:])),'V1_EP_VALID_ROWS')
        self.index=i
        self.call=dict(ids=ids.detach().cpu(),weights=weights.detach().cpu(),spans=spans)

    def observed_dispatch(self,dispatcher,args,kw,out):
        require(dispatcher is self.site.comm.token_dispatcher and
                self.extra.moe_comm_method is self.site.comm,'V1_DISPATCHER_CHANGED')
        self.dispatch(args,kw,out)

    def finalized(self,args,kw,out):
        t=self.call
        require(same(kw['hidden_states'],t['combined']) and kw['reduce_results'] is True
                and self.extra.moe_comm_method is self.site.comm and 'return_value' not in t,
                'V1_FINALIZE')
        t['return_value']=out

    def join(self,args):
        p=self.parent
        t=self.call
        routed,=args[1]
        require(t is not None and len(args)==2 and self.extra.moe_comm_method is self.site.comm,
                'V1_NO_DISPATCH')
        require(t['return_value'].shape==routed.shape and list(routed.shape)==
                [len(t['ids']),self.site.hidden],'V1_ROUTED_OUTPUT')
        p.inv.cache.pins['experts',self.index].check_live(p.inv.cache.model,p.inv.cache.prefix)
        self.facts.append(dict(logical=p.logical,physical=self.index,rows=len(t['ids']),
            ids=t['ids'].tolist(),k=self.site.k,experts=self.site.experts,
            start=self.site.start,stop=self.site.stop,local_pairs=len(t['plan'].local_order),
            sizes=t['sizes'],expanded=t['signed'].tolist(),order=fingerprint(t['plan'].local_order),
            invalid_probs=t['bad_prob'],direct_add_operand=same(t['return_value'],routed),
            dispatcher=type(self.site.comm.token_dispatcher).__name__,
            readers=[GMM_GATE,GMM,'npu_moe_token_unpermute','token_combine','finalize']))
        self.call=None

    def result(self):
        self.rows.clear()
        completed=self.call is None
        self.call=None
        return dict(complete=self.failure is None and completed and bool(self.facts)
                    and len(self.facts)==len(self.sites),failure=self.failure,
                    storage=self.inventory,reads=self.facts,rows=self.rows.report(),
                    sources=self.versions,qualification_granted=False)


class RoutedReference(SharedReference):
    def stage(self):
        super().stage()
        self.routed=Trace(self)
        self.routed.check(self.routed.stage)

    def join(self,base,*args,**kw):
        n=len(self.records)
        out=super().join(base,*args,**kw)
        if len(self.records)==n+1:
            self.routed.check(self.routed.join,args)
        return out

    def evidence(self):
        return dict(routed=self.routed.result() if hasattr(self,'routed') else None)
