"""Private operands at the actual visual Conv3d, with original output geometry."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from fault_injection.conv3d_natural import conv_arguments
from .primitives import mantissa
from .quant import substitute


def quant2(value,divisor=16):
    scale=value.float().abs().amax()/divisor
    safe=torch.where(scale==0,torch.ones_like(scale),scale)
    return (torch.round(value.float()/safe).clamp(-1,1)*scale).to(value.dtype)


def validate(module, handler=None):
    weight=getattr(module,'weight',None)
    if (not isinstance(weight,torch.Tensor) or weight.ndim!=5 or tuple(weight.shape[2:])!=(2,16,16)
            or module.training):
        raise ValueError('B3_REAL_PATCH_CONV3D_REQUIRED')
    actual=getattr(module,'_forward_method',None)
    if actual is not None:
        oot=getattr(module,'forward_oot',None)
        if (oot is None or getattr(actual,'__func__',actual) is not getattr(oot,'__func__',oot) or
                getattr(actual,'__self__',module) is not module):
            raise ValueError('B3_CONV3D_REAL_FORWARD_OOT_UNPROVEN')


def asymmetric_patch_padding(value):
    # F.pad order is left/right, top/bottom, front/back. The temporal axis
    # and Conv3d parameters stay unchanged; 16 + 15 = 31 still yields 1 cell.
    return torch.nn.functional.pad(value,(15,0,15,0,0,0),mode='constant',value=0)


class VisionMode(TorchDispatchMode):
    def __init__(self,runtime,site,module):
        super().__init__();self.r,self.site,self.module=runtime,site,module;self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};values=conv_arguments(func,args,kwargs)
        if values is None:return func(*args,**kwargs)
        r=self.r;index=r.indices[self.site];x,w,b=values['input'],values['weight'],values.get('bias')
        valid=(w is self.module.weight and b is self.module.bias and tuple(w.shape[2:])==(2,16,16) and
            tuple(x.shape[2:])==(2,16,16) and tuple(values['stride'])==(2,16,16) and
            tuple(values['padding'])==(0,0,0) and tuple(values['dilation'])==(1,1,1) and
            values['groups']==1 and not values.get('transposed',False) and not any(values.get('output_padding',())))
        if not valid:
            r.failure=r.failure or 'B3_VISUAL_ACTUAL_CONV_GEOMETRY_CHANGED';r.counts[index,2].add_(1)
            return func(*args,**kwargs)
        with _disable_current_modes():
            handler=r.recipe['handler'];changes={}
            if handler=='padding':changes['input']=asymmetric_patch_padding(x)
            elif handler in ('compute_precision','operand_cast'):
                changes={n:None if t is None else mantissa(t.to(torch.float16),0)
                         for n,t in (('input',x),('weight',w),('bias',b))}
            elif handler=='operand_quant':changes={'input':quant2(x),'weight':quant2(w)}
            elif handler=='input_quant':changes={'input':quant2(x)}
            else:raise ValueError('B3_VISUAL_HANDLER_UNKNOWN')
            events=[]
            if getattr(r,'acceptance_trace',None) is not None:
                from .quant_trace import prepare
                regions=[]
                for name,value in changes.items():
                    if value is None:continue
                    original=values[name]
                    oracle=(asymmetric_patch_padding(original.detach().cpu()) if handler=='padding' else
                        mantissa(original.detach().cpu().to(torch.float16),0)
                        if handler in ('compute_precision','operand_cast') else quant2(original.detach().cpu()))
                    regions.append((name,original,value,oracle))
                try:events=prepare(r,self.site,regions)
                except ValueError as error:
                    r.failure=r.failure or str(error);r.counts[index,2].add_(1)
                    return func(*args,**kwargs)
            if getattr(r,'effect_changes',None) is not None:
                from .effect_changes import observe
                for name,value in changes.items():
                    if value is not None and value.shape==values[name].shape:
                        # FP32 comparison preserves both operands' values across
                        # BF16 -> FP16 conversion; the real call is unchanged.
                        observe(r,self.site,values[name].float(),value.float(),name+'_operand_values')
            call_args,call_kwargs=substitute(func,args,kwargs,changes)
        result=func(*call_args,**call_kwargs).to(x.dtype)
        with _disable_current_modes():
            if events:
                from .quant_trace import consumed
                consumed(r,events,func._schema.name)
            if tuple(result.shape)!=(x.shape[0],w.shape[0],1,1,1):
                raise RuntimeError('B3_VISUAL_OUTPUT_GEOMETRY_CHANGED')
            r.counts[index,0].add_(1);self.calls+=1
            r.pending[result.untyped_storage().data_ptr()]=(index,result)
        return result


def install(runtime):
    sites={}
    for name,pairs in runtime.target_cache.items():
        if runtime.catalogue[name]['recipe']['kind']=='vision':sites.update(pairs)
    for site,module in sites.items():
        validate(module);original=module.forward
        def forward(*args,_site=site,_module=module,_original=original,**kwargs):
            r=runtime
            if r.owner is None or r.recipe['kind']!='vision' or _site not in r.indices:
                return _original(*args,**kwargs)
            mode=VisionMode(r,_site,_module)
            with mode:result=_original(*args,**kwargs)
            if mode.calls!=1:
                r.failure=r.failure or 'B3_REAL_VISUAL_CONV_CALL_UNPROVEN'
                r.counts[r.indices[_site],2].add_(1)
            return result
        runtime._pin(module,'forward',forward,permanent=True)
