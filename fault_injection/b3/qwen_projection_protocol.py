"""Actual dense Qwen projection storage and call sites; no observer inference."""
import torch
from .unreviewed_path import UnreviewedPath
from .mla_weight_protocol import bound


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_QWEN_PROJECTION_'+code)


def check(registry,decoder,runner,role,*,tp_group=None):
    from .qwen_dense_protocol import check as dense
    dense(registry,decoder,runner,activation=role=='decoder.dynamic_quant_projection')
    require(role in ('decoder.dynamic_quant_projection','attention.output_projection','decoder.final_mlp_output_projection.last_valid_token'),'ROLE_REQUIRED')
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    projects=[]
    if role=='decoder.final_mlp_output_projection.last_valid_token':
        projects=[(decoder.layers[-1].mlp.down_proj,'Row')]
    else:
        for layer in decoder.layers:
            if role=='decoder.dynamic_quant_projection':
                projects += [(layer.mlp.gate_up_proj,'MergedColumn'),(layer.mlp.down_proj,'Row')]
            if layer.layer_type=='full_attention':
                parent=getattr(layer,'self_attn',None);attr='o_proj'
            elif role=='decoder.dynamic_quant_projection':
                parent=getattr(layer,'linear_attn',None);attr='out_proj'
            else:continue
            projection=getattr(parent,attr,None);require(projection is not None,'OUTPUT_PROJECTION_REQUIRED')
            bound(registry,parent,'forward');projects.append((projection,'Row'))
    return validate_projects(registry,projects,tp_group)


def validate_projects(registry,projects,tp_group):
    require(bool(projects),'NO_TARGETS')
    schemes=set();storages=set();objects=set()
    for module,kind in projects:
        require(id(module) not in objects,'MODULE_SHARED');objects.add(id(module))
        require(type(module).__module__=='vllm_ascend.ops.linear' and type(module).__name__=='Ascend'+kind+'ParallelLinear','LINEAR_CLASS_REQUIRED')
        require(getattr(module,'custom_op',False) is None and getattr(module,'_chunk_size',0)==0,'CUSTOM_OR_CHUNK_UNREVIEWED')
        require(getattr(module,'tp_size',None)==tp_group.world_size and getattr(module,'tp_rank',None)==tp_group.rank_in_group,'ACTUAL_TP_REQUIRED')
        require(getattr(module,'return_bias',None) is True,'RETURN_CONTRACT_CHANGED')
        if kind=='Row':require(getattr(module,'input_is_parallel',None) is True and getattr(module,'reduce_results',None) is True,'ROW_SHARD_CONTRACT_CHANGED')
        else:require(getattr(module,'gather_output',None) is False,'LOCAL_COLUMN_REQUIRED')
        bound(registry,module,'forward')
        outer=getattr(module,'quant_method',None);scheme=getattr(outer,'quant_method',None)
        expected='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if registry.rules['profile']=='026' else 'w8a8.w8a8_dynamic')
        require(type(scheme).__module__==expected and type(scheme).__name__=='AscendW8A8DynamicLinearMethod' and getattr(scheme,'act_quant_type',None)==torch.int8,'W8A8_REQUIRED')
        require(id(scheme) not in schemes,'SCHEME_SHARED');schemes.add(id(scheme))
        bound(registry,outer,'apply');bound(registry,scheme,'apply')
        weight=getattr(module,'weight',None);scale=getattr(module,'weight_scale',None)
        require(isinstance(weight,torch.Tensor) and weight.ndim==2 and weight.dtype==torch.int8 and not weight.requires_grad,'WEIGHT_REQUIRED')
        require(isinstance(scale,torch.Tensor) and scale.dtype==torch.bfloat16 and scale.numel()==weight.shape[1] and not scale.requires_grad,'SCALE_REQUIRED')
        for tensor in (weight,scale):
            key=(str(tensor.device),tensor.untyped_storage().data_ptr());require(key not in storages,'STORAGE_SHARED');storages.add(key)
    return [m for m,_ in projects]


def targets(registry,definition,pairs):
    language=getattr(registry.model,'language_model',registry.model);decoder=getattr(language,'model',language)
    expected=check(registry,decoder,registry.runner,definition['scope'])
    require(len(pairs)==len(expected) and {id(x) for _,x in pairs}=={id(x) for x in expected},'TARGET_SET_CHANGED')
