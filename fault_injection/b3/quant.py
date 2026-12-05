"""Real DynamicQuant -> QMM argument routing, with private replacements only."""
import inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .primitives import activation_quant


SCHEME_SHA='ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de'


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
    def __init__(self,runtime,site,source):
        super().__init__();self.r=runtime;self.site=site;self.source=source
        self.pair=None;self.calls=0

    def failed(self,code):
        self.r.failure=self.r.failure or code
        self.r.counts[self.r.indices[self.site],2].add_(1)

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=func._schema.name.split('::')[-1]
        values={field.name:value for field,value in zip(func._schema.arguments,args)};values.update(kwargs)
        handler=self.r.recipe['handler'];index=self.r.indices[self.site]
        if name=='npu_dynamic_quant':
            result=func(*args,**kwargs)
            with _disable_current_modes():
                if self.pair is not None or not same(values.get('x',args[0] if args else None),self.source):
                    self.failed('B3_DYNAMIC_QUANT_SOURCE_JOIN_FAILED');return result
                if not isinstance(result,(tuple,list)) or len(result)!=2:
                    self.failed('B3_DYNAMIC_QUANT_RETURN_CHANGED');return result
                q,scale=result
                if handler in ('saturation','requant','floor','batch'):
                    if handler=='batch' and len(self.r.request_ids)<2:
                        self.r.skipped_batch_frames=getattr(self.r,'skipped_batch_frames',0)+1
                    else:
                        q,scale=activation_quant(self.source,scale,handler)
                self.pair=(q,scale)
            return q,scale
        if name=='npu_quant_matmul':
            with _disable_current_modes():
                if (self.pair is None or not same(values.get('x1'),self.pair[0]) or
                        not same(values.get('pertoken_scale'),self.pair[1])):
                    self.failed('B3_REAL_QMM_PAIR_UNPROVEN')
                    return func(*args,**kwargs)
                ps=self.pair[1];changes={}
                if handler=='scale_over':changes['pertoken_scale']=ps*64
                if handler=='scale_transfer':changes['pertoken_scale']=ps/256
                actual_args,actual_kwargs=substitute(func,args,kwargs,changes)
            result=func(*actual_args,**actual_kwargs)
            with _disable_current_modes():
                self.calls+=1
                if handler=='batch' and len(self.r.request_ids)<2:return result
                self.r.counts[index,0].add_(1)
                if handler=='accumulation_range':
                    from .matmul import limited_qmm_row
                    row=limited_qmm_row(values['x1'],values['x2'],values['scale'],ps,values.get('bias'))
                    replacement=result.clone();replacement[-1:]=row.to(result.dtype)
                    result=replacement
                    self.r.pending[result.untyped_storage().data_ptr()]=(index,result)
                elif handler=='requant_output':
                    scale=ps.float().reshape(-1,1)/256
                    safe=torch.where(scale==0,torch.ones_like(scale),scale)
                    result=(torch.round(result.float()/safe).clamp(-128,127)*scale).to(result.dtype)
                    self.r.pending[result.untyped_storage().data_ptr()]=(index,result)
                else:self.r.counts[index,1].add_(1)  # This actual QMM consumed substituted arguments.
            return result
        return func(*args,**kwargs)


def install(runtime):
    sites={}
    for name,pairs in runtime.target_cache.items():
        definition=runtime.catalogue[name]['recipe']
        if definition['kind'] in ('quant','input'):
            sites.update(pairs)
    seen=set()
    for site,module in sites.items():
        scheme=module.quant_method.quant_method
        if id(scheme) in seen:raise ValueError('B3_QUANT_SHARED_SCHEME_REFUSED')
        seen.add(id(scheme))
        if type(scheme).__name__!='AscendW8A8DynamicLinearMethod' or getattr(module,'_chunk_size',0)!=0:
            raise ValueError('B3_QUANT_SCHEME_LAYOUT_CHANGED')
        if runtime.model_device.type!='cpu' and runtime._source_sha(inspect.getsourcefile(type(scheme)))!=SCHEME_SHA:
            raise ValueError('B3_QUANT_SCHEME_SOURCE_CHANGED')
        original=scheme.apply
        def apply(layer,x,*args,_site=site,_module=module,_original=original,**kwargs):
            r=runtime
            if r.owner is None or _site not in r.indices or r.recipe['kind'] not in ('quant','input'):
                return _original(layer,x,*args,**kwargs)
            if layer is not _module:raise ValueError('B3_QUANT_MODULE_IDENTITY_CHANGED')
            if r.recipe['kind']=='input':
                x=x/256
                with _disable_current_modes():
                    index=r.indices[_site];r.counts[index,0].add_(1)
                    r.pending[x.untyped_storage().data_ptr()]=(index,x)
                return _original(layer,x,*args,**kwargs)
            mode=QuantMode(r,_site,x)
            with mode:result=_original(layer,x,*args,**kwargs)
            if mode.calls!=1:mode.failed('B3_SINGLE_REAL_QMM_REQUIRED')
            return result
        runtime._pin(scheme,'apply',apply,permanent=True)
