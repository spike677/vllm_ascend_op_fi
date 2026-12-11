"""Dense/shared MLA projection boundaries; routed expert internals are excluded."""
import inspect
import torch
from .unreviewed_path import UnreviewedPath
from .mla_weight_protocol import bound


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_MLA_LOCAL_'+code)


def check(registry,decoder,runner,*,tp_group=None):
    from .mla_module_protocol import check as module_check
    module_check(registry,decoder,runner)
    require(getattr(decoder.config,'q_lora_rank',False) is None,'DIRECT_Q_REQUIRED')
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    projects=[];activations=[];quant=[];column=[]
    excluded={k:[] for k in ('decoder.dynamic_quant_projection','decoder.local_column_projection','decoder.swiglu_output')}
    for layer in decoder.layers:
        attention=layer.self_attn;impl=attention.mla_attn.mla_attn.impl
        for attr,kind in (('o_proj','Row'),('q_proj','Column')):
            obj=getattr(attention,attr,None)
            require(obj is not None and getattr(impl,attr,None) is obj,'MLA_PROJECTION_ALIAS:'+attr)
            projects.append((obj,kind));(quant if kind=='Row' else column).append(obj)
        mlp=layer.mlp
        dense=[mlp] if type(mlp).__name__=='DeepseekV2MLP' else []
        shared=getattr(mlp,'shared_experts',None)
        if shared is not None:
            require(type(shared).__module__=='vllm.model_executor.models.deepseek_v2' and type(shared).__name__=='DeepseekV2MLP','SHARED_CLASS_REQUIRED')
            # The selected executor can bypass these Python linears/activation.
            # Its fused branch is not promoted by the ordinary dense proof.
            for role,attrs in (('decoder.dynamic_quant_projection',('gate_up_proj','down_proj')),('decoder.local_column_projection',('gate_up_proj',)),('decoder.swiglu_output',('act_fn',))):
                for attr in attrs:
                    obj=getattr(shared,attr,None);require(obj is not None,'SHARED_LAYOUT_CHANGED');excluded[role].append(obj)
        for dense_mlp in dense:
            require(type(dense_mlp).__module__=='vllm.model_executor.models.deepseek_v2' and type(dense_mlp).__name__=='DeepseekV2MLP','DENSE_SHARED_CLASS_REQUIRED')
            bound(registry,dense_mlp,'forward')
            act=getattr(dense_mlp,'act_fn',None)
            require(type(act).__module__=='vllm_ascend.ops.activation' and type(act).__name__=='AscendSiluAndMul','ACTIVATION_REQUIRED')
            selected=getattr(act,'_forward_method',None)
            require(callable(selected) and getattr(selected,'__self__',None) is act and getattr(selected,'__func__',None) is inspect.getattr_static(type(act),'forward_oot',None),'ACTIVATION_DISPATCH_CHANGED')
            registry.source(type(act));registry.source(selected);activations.append(act)
            for attr,kind in (('gate_up_proj','MergedColumn'),('down_proj','Row')):
                obj=getattr(dense_mlp,attr,None);require(obj is not None,'DENSE_PROJECTION_REQUIRED')
                projects.append((obj,kind));quant.append(obj)
                if kind=='MergedColumn':column.append(obj)
    require(bool(activations),'DENSE_ACTIVATION_ABSENT')
    seen=set();storages=set()
    for obj,kind in projects:
        require(type(obj).__module__=='vllm_ascend.ops.linear' and type(obj).__name__=='Ascend'+kind+'ParallelLinear','LINEAR_CLASS_REQUIRED')
        require(getattr(obj,'custom_op',False) is None and getattr(obj,'_chunk_size',0)==0,'CUSTOM_OR_CHUNK_UNREVIEWED')
        require(getattr(obj,'tp_size',None)==tp_group.world_size and getattr(obj,'tp_rank',None)==tp_group.rank_in_group,'ACTUAL_TP_REQUIRED')
        require(getattr(obj,'return_bias',None) is True,'RETURN_CONTRACT_CHANGED')
        if kind=='Row':require(getattr(obj,'input_is_parallel',None) is True,'ROW_INPUT_SHARD_REQUIRED')
        else:require(getattr(obj,'gather_output',None) is False,'LOCAL_COLUMN_REQUIRED')
        bound(registry,obj,'forward')
        outer=getattr(obj,'quant_method',None);scheme=getattr(outer,'quant_method',None)
        module='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if registry.rules['profile']=='026' else 'w8a8.w8a8_dynamic')
        require(type(scheme).__module__==module and type(scheme).__name__=='AscendW8A8DynamicLinearMethod' and getattr(scheme,'act_quant_type',None)==torch.int8,'W8A8_REQUIRED')
        require(id(scheme) not in seen,'SCHEME_SHARED');seen.add(id(scheme))
        bound(registry,outer,'apply');bound(registry,scheme,'apply')
        weight=getattr(obj,'weight',None);scale=getattr(obj,'weight_scale',None)
        require(isinstance(weight,torch.Tensor) and weight.ndim==2 and weight.dtype==torch.int8 and not weight.requires_grad,'WEIGHT_REQUIRED')
        require(isinstance(scale,torch.Tensor) and scale.dtype==torch.bfloat16 and scale.numel()==weight.shape[1] and not scale.requires_grad,'SCALE_REQUIRED')
        key=(str(weight.device),weight.untyped_storage().data_ptr());require(key not in storages,'STORAGE_SHARED');storages.add(key)
    return {'decoder.dynamic_quant_projection':quant,'decoder.local_column_projection':column,'decoder.swiglu_output':activations,'excluded':excluded}


def targets(registry,definition,pairs):
    model=getattr(registry.model,'language_model',registry.model);decoder=getattr(model,'model',model)
    expected=check(registry,decoder,registry.runner)[definition['scope']]
    actual=[obj for _,obj in pairs]
    require(len(actual)==len(expected) and {id(x) for x in actual}=={id(x) for x in expected},'TARGET_SET_CHANGED')


def selection(registry,role):
    model=getattr(registry.model,'language_model',registry.model);decoder=getattr(model,'model',model)
    value=check(registry,decoder,registry.runner)
    return dict(allowed={id(x) for x in value[role]},excluded={id(x) for x in value['excluded'][role]},reason='SHARED_EXPERT_EXECUTOR_BYPASSES_ORDINARY_BOUNDARY')
