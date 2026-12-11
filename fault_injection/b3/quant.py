"""Real DynamicQuant -> QMM argument routing, with private replacements only."""
import inspect
from .stack import SOURCES, source_matches
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .primitives import activation_quant


SCHEME_SHA=SOURCES['quant.dynamic']


def same(a,b):
    return (isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.device==b.device and
            a.dtype==b.dtype and a.data_ptr()==b.data_ptr() and a.shape==b.shape and a.stride()==b.stride())


def substitute(func,args,kwargs,changes):
    args=list(args);kwargs=dict(kwargs)
    for name,value in changes.items():
        index=next(i for i,f in enumerate(func._schema.arguments) if f.name==name)
        if index<len(args):args[index]=value
        else:kwargs[name]=value
    return args,kwargs


class QuantMode(TorchDispatchMode):
    def __init__(self,runtime,site,source,prepared_pair=None,pair_already_transformed=False):
        super().__init__();self.r=runtime;self.site=site;self.source=source
        self.pair=prepared_pair;self.prepared=prepared_pair is not None;self.calls=0
        self.pair_already_transformed=pair_already_transformed
        self.native_applied=False
        self.trace_events=[];self.trace_refused=False

    def failed(self,code):
        self.r.failure=self.r.failure or code
        self.r.counts[self.r.indices[self.site],2].add_(1)

    def replace_pair(self,q,scale):
        handler=self.r.recipe['handler'];old_q,old_scale=q,scale
        if handler in ('saturation','requant','floor','batch'):
            if handler=='batch' and len(self.r.request_ids)<2:
                self.r.skipped_batch_frames=getattr(self.r,'skipped_batch_frames',0)+1
            else:
                q,scale=activation_quant(self.source,scale,handler)
                if getattr(self.r,'acceptance_trace',None) is not None:
                    from .quant_trace import prepare
                    try:
                        rq,rs=activation_quant(self.source.detach().cpu(),old_scale.detach().cpu(),handler)
                        self.trace_events=prepare(self.r,self.site,[('quantized',old_q,q,rq),('scale',old_scale,scale,rs)])
                    except ValueError as error:
                        self.failed(str(error));self.trace_refused=True;q,scale=old_q,old_scale
        from .effect_changes import observe
        observe(self.r,self.site,old_q,q,'quantized')
        observe(self.r,self.site,old_scale,scale,'scale')
        return q,scale

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=func._schema.name.split('::')[-1]
        values={field.name:value for field,value in zip(func._schema.arguments,args)};values.update(kwargs)
        handler=self.r.recipe['handler'];index=self.r.indices[self.site]
        if name=='npu_dynamic_quant':
            pairs=[];saved=None;native_event=None
            if handler=='input_buffer_swap':
                from .native import owned_copy
                parents=[n for n in self.r.native_residuals if self.site.startswith(n+'.')]
                residual=self.r.native_residuals[parents[0]] if len(parents)==1 else None
                if len(self.r.request_ids)!=1:
                    self.r.skipped_multi_request_frames+=1
                elif (not isinstance(residual,torch.Tensor) or residual.shape!=self.source.shape or
                        residual.dtype!=self.source.dtype or not residual.is_contiguous() or not self.source.is_contiguous() or
                        residual.untyped_storage().data_ptr()==self.source.untyped_storage().data_ptr()):
                    from .native import mapping_diagnostic
                    mapping_diagnostic(self.r,self.site,residual,self.source,operator='npu_dynamic_quant')
                    self.failed('B3_NATIVE_FULL_RESIDUAL_INPUT_MAPPING_UNPROVEN')
                else:
                    with _disable_current_modes():
                        if getattr(self.r,'acceptance_trace',None) is not None:
                            from . import native_trace
                            native_event,allowed=native_trace.prepare(self.r,self.site,self.source,residual)
                            if not allowed:return func(*args,**kwargs)
                        saved=self.source.clone();pairs=owned_copy(self.r.native,self.source,residual)
                        from .effect_changes import observe
                        observe(self.r,self.site,saved,self.source,'native_input_region')
                        self.native_applied=True
                        if native_event is not None:native_trace.applied(self.r,native_event,self.source)
            result=func(*args,**kwargs)
            if pairs:
                from .native import complete_copy
                with _disable_current_modes():
                    complete_copy(self.r.native,pairs)
                    restored=(saved.view(torch.int16)==self.source.view(torch.int16)).all()
                    self.r.counts[index,2].add_((~restored).to(torch.int64))
                    if native_event is not None:native_trace.finish(self.r,native_event,self.source,func._schema.name)
            with _disable_current_modes():
                if self.pair is not None or not same(values.get('x',args[0] if args else None),self.source):
                    self.failed('B3_DYNAMIC_QUANT_SOURCE_JOIN_FAILED');return result
                if not isinstance(result,(tuple,list)) or len(result)!=2:
                    self.failed('B3_DYNAMIC_QUANT_RETURN_CHANGED');return result
                q,scale=result
                q,scale=self.replace_pair(q,scale)
                self.pair=(q,scale)
            return q,scale
        if name=='npu_quant_matmul':
            with _disable_current_modes():
                if (self.pair is None or not same(values.get('x1'),self.pair[0]) or
                        not same(values.get('pertoken_scale'),self.pair[1])):
                    self.failed('B3_REAL_QMM_PAIR_UNPROVEN')
                    return func(*args,**kwargs)
                ps=self.pair[1];changes={}
                if self.prepared and not self.pair_already_transformed and handler in ('saturation','requant','floor','batch'):
                    q,ps=self.replace_pair(*self.pair)
                    changes.update(x1=q,pertoken_scale=ps)
                if handler=='scale_over' and not self.pair_already_transformed:changes['pertoken_scale']=ps*64
                if handler=='scale_transfer' and not self.pair_already_transformed:changes['pertoken_scale']=ps/256
                if handler in ('scale_over','scale_transfer') and changes and getattr(self.r,'acceptance_trace',None) is not None:
                    from .quant_trace import prepare
                    try:
                        oracle=ps.detach().cpu()*64 if handler=='scale_over' else ps.detach().cpu()/256
                        self.trace_events=prepare(self.r,self.site,[('scale',ps,changes['pertoken_scale'],oracle)])
                    except ValueError as error:
                        self.failed(str(error));self.trace_refused=True;changes={}
                from .effect_changes import observe
                if handler in ('scale_over','scale_transfer') and changes:
                    observe(self.r,self.site,ps,changes['pertoken_scale'],'scale')
                actual_args,actual_kwargs=substitute(func,args,kwargs,changes)
            result=func(*actual_args,**actual_kwargs)
            with _disable_current_modes():
                self.calls+=1
                if self.trace_refused:return result
                if handler=='input_buffer_swap' and not self.native_applied:return result
                if handler=='batch' and len(self.r.request_ids)<2:return result
                if self.trace_events:
                    from .quant_trace import consumed
                    try:consumed(self.r,self.trace_events,func._schema.name)
                    except ValueError as error:self.failed(str(error))
                self.r.counts[index,0].add_(1)
                if handler=='accumulation_range':
                    from .matmul import limited_qmm_row
                    row=limited_qmm_row(values['x1'],values['x2'],values['scale'],ps,values.get('bias'))
                    replacement=result.clone();replacement[-1:]=row.to(result.dtype)
                    if getattr(self.r,'acceptance_trace',None) is not None:
                        original=result
                        def reference():
                            q=values['x1'].detach().cpu();w=values['x2'].detach().cpu()
                            included=max(1,q.shape[1]//64)
                            exact=(q[-1:,:included].to(torch.int64) @ w[:included].to(torch.int64)).float()
                            exact=exact*ps.detach().cpu().reshape(-1)[-1].float()*values['scale'].detach().cpu().reshape(1,-1).float()
                            bias=values.get('bias')
                            if bias is not None:exact=exact+bias.detach().cpu().float()
                            expected=original.detach().cpu().clone();expected[-1:]=exact.to(expected.dtype)
                            return expected
                        replacement=self.r._trace_replacement(self.site,original,replacement,reference)
                        if replacement is original:
                            self.r.counts[index,0].sub_(1)
                            return original
                    observe(self.r,self.site,result,replacement,'output')
                    result=replacement
                    self.r.pending[result.untyped_storage().data_ptr()]=(index,result)
                elif handler=='requant_output':
                    scale=ps.float().reshape(-1,1)/256
                    safe=torch.where(scale==0,torch.ones_like(scale),scale)
                    original=result
                    result=(torch.round(original.float()/safe).clamp(-128,127)*scale).to(original.dtype)
                    if getattr(self.r,'acceptance_trace',None) is not None:
                        def reference():
                            cpu_scale=ps.detach().cpu().float().reshape(-1,1)/256
                            cpu_safe=torch.where(cpu_scale==0,torch.ones_like(cpu_scale),cpu_scale)
                            return (torch.round(original.detach().cpu().float()/cpu_safe).clamp(-128,127)*cpu_scale).to(original.dtype)
                        result=self.r._trace_replacement(self.site,original,result,reference)
                        if result is original:
                            self.r.counts[index,0].sub_(1)
                            return result
                    observe(self.r,self.site,original,result,'output')
                    self.r.pending[result.untyped_storage().data_ptr()]=(index,result)
                else:
                    self.r.counts[index,1].add_(1)  # This actual QMM consumed substituted arguments.
                    from .quant_component import consumed
                    consumed(self.r,self.site,func._schema.name)
            return result
        return func(*args,**kwargs)


class DailyQuantMode(QuantMode):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        from .daily_policy import enabled
        if not enabled(self.r) or self.r.recipe['kind'].startswith('native_'):
            return super().__torch_dispatch__(func,types,args,kwargs)
        outcome={}
        class Once:
            _schema=func._schema
            def __call__(_, *actual_args, **actual_kwargs):
                outcome['started']=True
                result=func(*actual_args,**actual_kwargs)
                outcome['result']=result
                return result
        try:return super().__torch_dispatch__(Once(),types,args,kwargs)
        except Exception as error:
            from .daily_recovery import defer
            defer(self.r,error)
            self.r.counts[self.r.indices[self.site],2].add_(1)
            if 'result' in outcome:return outcome['result']
            if not outcome.get('started'):return func(*args,**(kwargs or {}))
            # A real framework operator failed without a result. Never replay
            # it or invent a tensor; the host retains the first engine error.
            raise



def validated_sites(runtime):
    sites={}
    for name,pairs in runtime.target_cache.items():
        definition=runtime.catalogue[name]['recipe']
        if definition['kind'] in ('quant','input','native_input'):
            sites.update(pairs)
    validate_pairs(runtime, sites.items())
    return sites


def validate_pairs(runtime, pairs):
    seen=set()
    for site,module in pairs:
        scheme=module.quant_method.quant_method
        if id(scheme) in seen:raise ValueError('B3_QUANT_SHARED_SCHEME_REFUSED')
        seen.add(id(scheme))
        if type(scheme).__name__!='AscendW8A8DynamicLinearMethod' or getattr(module,'_chunk_size',0)!=0:
            raise ValueError('B3_QUANT_SCHEME_LAYOUT_CHANGED')
        if runtime.model_device.type!='cpu' and not source_matches(runtime,'quant.dynamic',inspect.getsourcefile(type(scheme))):
            raise ValueError('B3_QUANT_SCHEME_SOURCE_CHANGED')
        from .prepared_runtime import declared_prepared_type
        declared_prepared_type(runtime,scheme)


def install(runtime):
    from .quant_component import select
    from .prepared_runtime import declared_prepared_type
    sites=validated_sites(runtime)
    from .shared_prepared_runtime import install as install_shared
    install_shared(runtime,sites)
    # Select all sites before installing any wrapper; incomplete/ambiguous
    # facts must not leave a partially installed set of dispatchers.
    selected={site:select(runtime,site,module,declared_prepared_type(runtime,module.quant_method.quant_method))
              for site,module in sites.items()}
    runtime.quant_components=selected
    for site,module in sites.items():
        scheme=module.quant_method.quant_method
        original=scheme.apply
        from .prepared_runtime import install_producer,apply_prepared
        prepared_type=install_producer(runtime,site,module,scheme)
        def apply(layer,x,*args,_site=site,_module=module,_original=original,_prepared_type=prepared_type,**kwargs):
            r=runtime
            if r.owner is None or getattr(r,'daily_suspended',False) or _site not in r.indices or r.recipe['kind'] not in ('quant','input','native_input'):
                return _original(layer,x,*args,**kwargs)
            if layer is not _module:
                from .daily_recovery import defer
                if not defer(r,'B3_QUANT_MODULE_IDENTITY_CHANGED'):raise ValueError('B3_QUANT_MODULE_IDENTITY_CHANGED')
                return _original(layer,x,*args,**kwargs)
            from .execution_policy import quant_begin,quant_end
            ticket=quant_begin(r,_site,'Tensor' if isinstance(x,torch.Tensor) else 'Prepared')
            try:
                if not isinstance(x,torch.Tensor):
                    return apply_prepared(r,_site,_prepared_type,_original,layer,x,args,kwargs)
                if r.recipe['kind']=='input':
                    original=x
                    x=x/256
                    from .effect_changes import observe
                    observe(r,_site,original,x,'input')
                    with _disable_current_modes():
                        if r.acceptance_trace is not None:
                            x=r._trace_replacement(_site,original,x,lambda:original.detach().cpu()/256)
                            if x is original:return _original(layer,x,*args,**kwargs)
                        index=r.indices[_site];r.counts[index,0].add_(1)
                        r.pending[x.untyped_storage().data_ptr()]=(index,x)
                    return _original(layer,x,*args,**kwargs)
                from .daily_policy import enabled
                mode=(DailyQuantMode if enabled(r) and not r.recipe['kind'].startswith('native_') else QuantMode)(r,_site,x)
                with mode:result=_original(layer,x,*args,**kwargs)
                if mode.calls!=1:mode.failed('B3_SINGLE_REAL_QMM_REQUIRED')
                return result
            finally:quant_end(r,_site,ticket)
        runtime._pin(scheme,'apply',selected[site].bind(apply),permanent=True)
