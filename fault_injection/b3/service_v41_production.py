"""V1 attention projections with per-step validation of actual quantization readers.

Require a bound reader and complete request spans on each actual token axis.
There is no permission or control path here. A QMM read does not assert a
changed sparse selection, a shared-cache read or an MLA output difference.
"""
from collections import Counter
from functools import partial
import threading

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .service_v41_rows import QueryRows
from .service_projection_events import require


class V41Production(SqueezeV1):
    """One set of operator pins for direct apply and split CV operations."""

    def __init__(self,dispatch,links,ops,*,stream,replay_plan=None):
        require(links.cache is dispatch.cache and dispatch.cache.profile=='v41'
                and callable(stream) and not dispatch.shared, 'V41_DOMAIN')
        self.dispatch,self.links,self.stream=dispatch,links,stream
        self._init_schedule(dispatch.runner,None,ops,dispatch.spec,dispatch.measure)
        self.scope=None
        self.query_rows=QueryRows(self.runner,replay_plan)
        self.batch_axis=None
        self.calls=Counter()
        self.cv={}
        self.fallbacks={}
        self.targets={}
        self.qr={}
        self.paths={}
        for path,owners in dispatch.scope.physical:
            require(len(owners)==1,'V41_SHARED_COLUMN')
            role,i,split=owners[0]
            require(role in ('query','index_query') and split is None,'V41_TARGET')
            obj=dispatch.modules[path]
            require(i in links.pins and (role!='index_query' or links.topk.get(i)==i),
                    'V41_SOURCE')
            self.targets[id(obj)]=(role,i,path)
            self.paths[role,i]=path
            if role=='query':
                pin=links.pins[i]
                if pin.facts['main_route']=='cv_module':
                    cv=pin.refs[0].dsa_attn.dsa_attn.impl.cv_wq_b
                    require(cv.linear is obj and id(cv) not in self.fallbacks,'V41_CV_MODULE')
                    self.fallbacks[id(cv)]=(cv,obj,path)
                if pin.facts['main_route']=='cv_quantize_matmul':
                    cv=pin.refs[0].dsa_attn.dsa_attn.impl.cv_wq_b
                    require(cv.linear is obj and id(cv) not in self.cv,'V41_CV')
                    self.cv[id(cv)]=(cv,obj)
        self._recheck()

    def _recheck(self):
        live=self.links.view(self.runner,self.dispatch.identity,wrappers=self.pins)
        missing=set(live['unresolved'])|set(live['upstream_unresolved'])
        require(all(str(i) not in missing for _,i in self.paths),'V41_BROKEN_EDGE')
        for cv,obj in self.cv.values():
            require(cv.linear is obj and cv._has_communication is False
                    and cv._is_w8a8_dynamic is True and cv._quant_method is obj.quant_method,
                    'V41_CV_REPLACED')

    def attach(self):
        require(not self.pins and not self.steps and not self.dispatch.failure,'ATTACHED')
        cfg=self.runner.vllm_config
        p=cfg.parallel_config
        require(cfg.model_config.enforce_eager and not p.enable_dbo
                and p.pipeline_parallel_size==p.data_parallel_size==1
                and p.prefill_context_parallel_size==self.runner.dcp_size==1
                and self.runner.use_dcp is False and cfg.speculative_config is None
                and cfg.lora_config is None and cfg.kv_transfer_config is None,'V41_V1_SCHEDULE')
        self._recheck()
        schemes={}
        for module in self.dispatch.modules.values():
            scheme=module.quant_method.quant_method
            require(scheme.act_quant_type==torch.int8 and getattr(module,'bias',None) is None,
                    'V41_SCHEME')
            schemes[id(scheme)]=scheme
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'_prepare_inputs',self.prepare)
            self._bind(self.ops,'npu_dynamic_quant',self.dq)
            self._bind(self.ops,'npu_quant_matmul',self.qmm)
            for scheme in schemes.values():
                self._bind(scheme,'apply',self.project)
            for cv,obj,path in self.fallbacks.values():
                self._bind(cv,'matmul',partial(self.fallback,cv,obj,path))
            for cv,obj in self.cv.values():
                self._bind(cv,'quantize',partial(self.split,obj,'quantize'))
                self._bind(cv,'matmul',partial(self.split,obj,'matmul'))
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        require(self.thread is self.frame is self.scope is None and not self.qr,'OVERLAP')
        self.thread=threading.get_ident()
        try:
            require(all(getattr(o,k) is h for o,k,h,_,_ in self.pins),'METHOD_CHANGED')
            self._recheck()
            self.dispatch.begin(self.pins)
            result=base(scheduler_output,*args,**kwargs)
            require(not self.first_failure and not self.qr,'V41_UNPAIRED')
            if self.batch_axis is not None:
                self.batch_axis.record(self.frame,self.query_rows.mapped,self.dispatch.step.readbacks)
            self.dispatch.end()
            return result
        except Exception as error:
            self.dispatch.abort(error)
            raise
        finally:
            self.thread=self.frame=self.scope=None
            self.qr.clear()
            self.query_rows.clear()

    def project(self,base,*args,**kwargs):
        obj=args[0] if args else kwargs.get('layer')
        if self.thread!=threading.get_ident() or id(obj) not in self.targets:
            return base(*args,**kwargs)
        source=args[1] if len(args)>1 else kwargs.get('x')
        return self._call('module',obj,source,base,args,kwargs)

    def fallback(self,cv,obj,path,base,*args,**kwargs):
        # With communication the wrapper calls the full linear method. Do
        # not enter the producer twice, even when the nested call is local.
        if self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        require(cv.linear is obj and cv._has_communication is True
                and self.scope is None and path not in self.dispatch.step.consumed,
                'V41_COMM_OWNER')
        result=base(*args,**kwargs)
        require(path in self.dispatch.step.consumed,'V41_COMM_NO_READER')
        self.calls[path,'fallback']+=1
        return result

    def split(self,obj,kind,base,*args,**kwargs):
        if self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        source=(args[0] if args else kwargs.get('x')) if kind=='quantize' else None
        return self._call(kind,obj,source,base,args,kwargs)

    def _call(self,kind,obj,source,base,args,kwargs):
        require(self.scope is None and self.frame is not None and not self.first_failure,
                'V41_STEP')
        role,i,path=self.targets[id(obj)]
        require(path not in self.dispatch.step.consumed, 'V41_ALREADY_CONSUMED')
        if kind!='matmul':
            require(isinstance(source,torch.Tensor) and source.ndim==2,'V41_QR')
            if ('query',i) in self.paths and ('index_query',i) in self.paths:
                if role=='query':
                    require(i not in self.qr,'V41_DUPLICATE_QUERY')
                    self.qr[i]=source
                else:
                    require(same(source,self.qr.pop(i,None)), 'V41_INDEX_INPUT')
        self.scope=(kind,obj,source)
        try:
            result=base(*args,**kwargs)
            step=self.dispatch.step
            if kind=='quantize':
                require(path in step.pending,'V41_MISSING_DQ')
            else:
                require(path in step.consumed,'V41_MISSING_QMM')
            self.calls[(path,kind)]+=1
            return result
        finally:
            self.scope=None

    def dq(self,base,x,*args,**kwargs):
        if self.thread!=threading.get_ident() or self.scope is None:
            return base(x,*args,**kwargs)
        kind,obj,source=self.scope
        expected={} if kind=='quantize' else {'dst_type':torch.int8}
        require(kind!='matmul' and same(x,source) and not args and kwargs==expected,
                'V41_QUANT_ARGUMENTS')
        _,layer,_=self.targets[id(obj)]
        spans=self.query_rows.spans(self.frame,layer,len(x))
        stream=self.stream()
        raw=base(x,*args,**kwargs)
        require(stream==self.stream(),'STREAM_CHANGED')
        return self.dispatch.produce(obj,x,raw,spans,stream)

    def qmm(self,base,*args,**kwargs):
        if self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        if self.scope is None:
            self.dispatch.step.outside(args[0] if args else kwargs.get('x1'),
                                       kwargs.get('pertoken_scale'))
            w=args[1] if len(args)>1 else kwargs.get('x2')
            require(not any(same(w,m.weight) for m in self.dispatch.modules.values()),
                    'QMM_OUTSIDE_CALL')
            return base(*args,**kwargs)
        kind,obj,_=self.scope
        require(kind!='quantize','V41_EARLY_QMM')
        return self.dispatch.consume(obj,self.stream(),base,*args,**kwargs)

    def report(self):
        out=self.dispatch.report()
        if self.batch_axis is not None:
            out['batch_axis']=self.batch_axis.evidence()
        routes={path:{k:self.calls[path,k] for k in ('module','quantize','matmul')}
                for path in self.dispatch.modules}
        return dict(out,query_axis=self.query_rows.report(),actual_routes=routes,cv_fallbacks={
                    p:self.calls[p,'fallback'] for _,_,p in self.fallbacks.values()},pins=len(self.pins),
                    idle=not self.pins and not self.qr and self.thread is self.frame
                    is self.scope is self.dispatch.step is None)
