"""Local column and residual-input joins, including eager GDN stream ordering."""
import torch
from .qwen_dense_protocol import check as dense, bound
from .qwen_projection_protocol import validate_projects
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_QWEN_LOCAL_'+code)


def check(registry,decoder,runner,role,*,tp_group=None):
    dense(registry,decoder,runner)
    require(role in ('decoder.local_column_projection','decoder.native_residual_projection'),'ROLE_REQUIRED')
    require(getattr(runner.vllm_config,'lora_config',None) is None,'LORA_UNREVIEWED')
    require(list(getattr(decoder.config,'layer_types',()))==[l.layer_type for l in decoder.layers],'LAYER_SELECTION_CHANGED')
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    projects=[]
    for layer in decoder.layers:
        projects.append((layer.mlp.gate_up_proj,'MergedColumn'))
        if layer.layer_type=='full_attention':
            parent=getattr(layer,'self_attn',None)
            require(parent is not None,'ATTENTION_REQUIRED')
            bound(registry,parent,'forward','vllm_ascend.patch.worker.patch_qwen3_5','AscendQwen3NextAttention.forward')
            projects.append((getattr(parent,'qkv_proj',None),'QKV'))
        else:
            parent=getattr(layer,'linear_attn',None)
            require(parent is not None,'GDN_REQUIRED')
            module='vllm_ascend.'+('ops.gdn' if registry.rules['profile']=='026' else 'attention.gdn')
            bound(registry,parent,'forward',module,'AscendGatedDeltaNetAttention.forward')
            require(not hasattr(parent,'in_proj_qkv') and getattr(parent,'gqa_interleaved_layout',None) is False,'GDN_LAYOUT_UNREVIEWED')
            require(getattr(getattr(parent,'out_proj',None),'pcp_group',None) is None,'GDN_PCP_UNREVIEWED')
            projects.extend((getattr(parent,attr,None),'MergedColumn') for attr in ('in_proj_qkvz','in_proj_ba'))
        if role=='decoder.native_residual_projection':
            width=getattr(decoder.config,'hidden_size',None)
            require(isinstance(width,int) and width>0,'HIDDEN_WIDTH_REQUIRED')
            for norm in (layer.input_layernorm,layer.post_attention_layernorm):
                weight=getattr(norm,'weight',None)
                require(isinstance(weight,torch.Tensor) and weight.dtype==torch.bfloat16 and weight.numel()==width,'RESIDUAL_WIDTH_CHANGED')
                from .mla_weight_protocol import bound as source_bound
                source_bound(registry,norm,'forward')
    result=validate_projects(registry,projects,tp_group)
    if role=='decoder.native_residual_projection':
        width=decoder.config.hidden_size
        require(all(getattr(m,'input_size_per_partition',None)==width and m.weight.shape[0]==width for m in result),'WHOLE_ROW_WIDTH_CHANGED')
        from .native import configuration
        configuration()
    return result


def targets(registry,definition,pairs):
    language=getattr(registry.model,'language_model',registry.model);decoder=getattr(language,'model',language)
    expected=check(registry,decoder,registry.runner,definition['scope'])
    require(len(pairs)==len(expected) and {id(m) for _,m in pairs}=={id(m) for m in expected},'TARGET_SET_CHANGED')
