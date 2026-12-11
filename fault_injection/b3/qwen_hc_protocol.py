"""Source-reviewed Qwen4 completed MoE output, consumed by delayed HC."""
import torch
from .qwen_dense_protocol import bound
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_QWEN_HC_'+code)


def check(registry,decoder,runner):
    cfg=getattr(runner,'vllm_config',None);mc=getattr(cfg,'model_config',None);pc=getattr(cfg,'parallel_config',None)
    require(registry.rules['profile']=='qwen4','IMAGE_REQUIRED')
    require(getattr(mc,'enforce_eager',None) is True and getattr(mc,'dtype',None)==torch.bfloat16,'EAGER_BF16_REQUIRED')
    require(all(getattr(pc,n,None)==1 for n in ('pipeline_parallel_size','data_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_UNREVIEWED')
    require(getattr(cfg,'speculative_config',None) is None and getattr(cfg,'lora_config',None) is None,'SPECULATIVE_OR_LORA_UNREVIEWED')
    text=getattr(decoder,'config',None);layers=list(getattr(decoder,'layers',()))
    require(getattr(text,'model_type',None)=='qwen4_exp_text' and getattr(text,'hc_per_branch_norm',True) is True,'MODEL_REQUIRED')
    require(len(layers)>0 and len(layers)==getattr(text,'num_hidden_layers',None) and getattr(decoder,'start_layer',None)==0 and getattr(decoder,'end_layer',None)==len(layers),'FULL_LAYER_SET_REQUIRED')
    require(list(getattr(text,'layer_types',()))==[getattr(l,'layer_type',None) for l in layers],'LAYER_SET_CHANGED')
    require(getattr(decoder,'use_hc_sequence_parallel',None) is False and getattr(pc,'use_sequence_parallel_moe',None) is False,'SP_UNREVIEWED')
    bound(registry,decoder,'forward','vllm_ascend.models.qwen4_exp.model','AscendQwen4ExpModel.forward')
    from vllm_ascend.models.qwen4_exp import hc_fused
    registry.source(hc_fused._hc_decomposed_scope_active)
    require(hc_fused._hc_decomposed_scope_active() is False,'GRAPH_SCOPE_UNREVIEWED')
    result=[];hcs=[getattr(decoder,'hyper_connection_mixer',None)]
    for layer in layers:
        require(type(layer).__module__=='vllm.models.qwen4_exp.amd.model' and type(layer).__name__=='Qwen4ExpDecoderLayer','LAYER_REQUIRED')
        require(getattr(layer,'use_sequence_parallel',None) is False and getattr(layer,'use_hc_sequence_parallel',None) is False,'LAYER_SP_UNREVIEWED')
        bound(registry,layer,'forward','vllm.models.qwen4_exp.amd.model','Qwen4ExpDecoderLayer.forward')
        mlp=getattr(layer,'mlp',None)
        require(type(mlp).__module__=='vllm.models.qwen4_exp.amd.model' and type(mlp).__name__=='Qwen4ExpSparseMoeBlock','MOE_CLASS_REQUIRED')
        require(getattr(mlp,'is_sequence_parallel',None) is False,'MOE_SP_UNREVIEWED')
        bound(registry,mlp,'forward','vllm.model_executor.models.qwen3_next','Qwen3NextSparseMoeBlock.forward')
        result.append(mlp);hcs.extend((getattr(layer,'attn_hyper_connection',None),getattr(layer,'mlp_hyper_connection',None)))
    require(len({id(m) for m in result})==len(result),'SHARED_MOE_UNREVIEWED')
    for h in hcs:
        require(type(h) is hc_fused.AscendTextGatedResidual,'HC_CLASS_REQUIRED')
        require(getattr(h,'_textgr_enabled',None) is True and isinstance(getattr(h,'_textgr_gamma',None),torch.Tensor),'HC_UNPREPARED')
        require(getattr(h,'hyper_hidden_size',None)==text.hc_count*text.hidden_size and getattr(h,'hc_count',None)==text.hc_count,'HC_GEOMETRY_CHANGED')
        for method in ('mix','combine','combine_and_mix','_can_mix_textgr_nz'):
            bound(registry,h,method,hc_fused.__name__,'AscendTextGatedResidual.'+method)
    return result


def targets(registry,definition,pairs):
    language=getattr(registry.model,'language_model',registry.model);decoder=getattr(language,'model',language)
    expected=check(registry,decoder,registry.runner)
    require(len(pairs)==len(expected) and {id(o) for _,o in pairs}=={id(o) for o in expected},'TARGET_COHORT_CHANGED')
