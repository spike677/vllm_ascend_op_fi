"""Require the reviewed dense MLA -> ordinary W8A8 o_proj storage chain."""
import inspect
import torch
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_MLA_WEIGHT_'+code)


def bound(registry,obj,name):
    fn=getattr(obj,name,None)
    require(callable(fn) and getattr(fn,'__self__',None) is obj and
        getattr(fn,'__func__',None) is inspect.getattr_static(type(obj),name,None),'CALLABLE_CHANGED:'+name)
    registry.source(type(obj));registry.source(fn)


def check(registry,decoder,runner,*,tp_group=None):
    from .mla_norm_protocol import check as check_mla
    check_mla(registry,decoder,runner)
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    seen=set()
    for layer in decoder.layers:
        attention=layer.self_attn;projection=getattr(attention,'o_proj',None)
        impl=attention.mla_attn.mla_attn.impl
        require(projection is not None and getattr(impl,'o_proj',None) is projection,'PROJECTION_ALIAS_CHANGED')
        require(type(projection).__module__=='vllm_ascend.ops.linear' and
                type(projection).__name__=='AscendRowParallelLinear','ROW_PROJECTION_REQUIRED')
        require(getattr(projection,'custom_op',False) is None,'CUSTOM_PARALLEL_UNREVIEWED')
        require(getattr(projection,'input_is_parallel',None) is True and
                getattr(projection,'reduce_results',None) is True and
                getattr(projection,'return_bias',None) is True,'ROW_RETURN_CONTRACT_CHANGED')
        require(getattr(projection,'tp_size',None)==tp_group.world_size and
                getattr(projection,'tp_rank',None)==tp_group.rank_in_group,'ACTUAL_TP_REQUIRED')
        require(getattr(projection,'_chunk_size',0)==0,'CHUNKED_UNREVIEWED')
        bound(registry,projection,'forward');bound(registry,impl,'forward')
        outer=getattr(projection,'quant_method',None);scheme=getattr(outer,'quant_method',None)
        module='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if registry.rules['profile']=='026' else 'w8a8.w8a8_dynamic')
        require(type(scheme).__module__==module and type(scheme).__name__=='AscendW8A8DynamicLinearMethod','W8A8_SCHEME_REQUIRED')
        bound(registry,outer,'apply');bound(registry,scheme,'apply')
        require(getattr(scheme,'act_quant_type',None)==torch.int8,'INT8_ACTIVATION_REQUIRED')
        weight=getattr(projection,'weight',None);scale=getattr(projection,'weight_scale',None);derived=getattr(projection,'weight_scale_fp32',None)
        require(isinstance(weight,torch.Tensor) and weight.dtype==torch.int8 and weight.ndim==2 and not weight.requires_grad,'INT8_STORAGE_REQUIRED')
        require(isinstance(scale,torch.Tensor) and scale.dtype==torch.bfloat16 and scale.is_contiguous() and not scale.requires_grad and
                isinstance(derived,torch.Tensor) and derived.dtype==torch.float32 and derived.is_contiguous() and
                torch.equal(derived,scale.float()),'SCALE_REPRESENTATIONS_CHANGED')
        for tensor in (weight,scale,derived):
            key=(str(tensor.device),tensor.untyped_storage().data_ptr())
            require(key not in seen,'PARAMETER_STORAGE_SHARED');seen.add(key)
