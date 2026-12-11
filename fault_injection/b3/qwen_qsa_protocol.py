"""Exact two-reader QSA cohort for reviewed INT8 shared quantization."""
import torch
from .mla_weight_protocol import bound
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_QSA_QUANT_'+code)


def check(registry,decoder,runner,*,tp_group=None):
    from .shared_prepared_runtime import groups,PARENT
    cfg=getattr(runner,'vllm_config',None);mc=getattr(cfg,'model_config',None);pc=getattr(cfg,'parallel_config',None)
    require(registry.rules['profile']=='qwen4','IMAGE_REQUIRED')
    require(getattr(mc,'enforce_eager',None) is True and getattr(mc,'dtype',None)==torch.bfloat16,'EAGER_BF16_REQUIRED')
    require(all(getattr(pc,n,None)==1 for n in ('pipeline_parallel_size','data_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_UNREVIEWED')
    require(getattr(cfg,'speculative_config',None) is None and getattr(cfg,'lora_config',None) is None,'SPECULATIVE_OR_LORA_UNREVIEWED')
    text=getattr(decoder,'config',None);layers=list(getattr(decoder,'layers',()))
    require(getattr(text,'model_type',None)=='qwen4_moe_text','MODEL_REQUIRED')
    require(len(layers)>0 and len(layers)==getattr(text,'num_hidden_layers',None) and getattr(decoder,'start_layer',None)==0 and getattr(decoder,'end_layer',None)==len(layers),'FULL_LAYER_SET_REQUIRED')
    require(list(getattr(text,'layer_types',()))==[getattr(l,'layer_type',None) for l in layers],'LAYER_SET_CHANGED')
    require(not getattr(decoder,'use_sequence_parallel',False),'SEQUENCE_PARALLEL_UNREVIEWED')
    modules=dict(registry.model.named_modules());plans=groups(registry.model,registry)
    selected=[getattr(l,'self_attn',None) for l in layers if l.layer_type=='full_attention']
    require(bool(plans) and len(plans)==len(selected) and {id(modules[p['parent']]) for p in plans}=={id(x) for x in selected},'PARENT_COHORT_CHANGED')
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    result=[];schemes=set();storages=set()
    for parent in selected:
        require(type(parent).__module__+'.'+type(parent).__qualname__==PARENT,'PARENT_CLASS_REQUIRED')
        require(getattr(parent,'fuse_indexer_projection',None) is False and getattr(parent,'attn_output_gate',None) is True,'FUSED_OR_UNGATED_UNREVIEWED')
        bound(registry,parent,'forward');bound(registry,parent,'_run_qsa')
        indexer=parent.indexer
        require(type(indexer).__module__=='vllm_ascend.models.qwen4_exp.qsa' and type(indexer).__name__=='AscendQSAIndexer','INDEXER_CLASS_REQUIRED')
        for method in ('forward','project_qk'):bound(registry,indexer,method)
        for obj,kind in ((parent.qkv_proj,'QKV'),(indexer.index_qk_proj,'Replicated')):
            expected='AscendReplicatedLinear' if kind=='Replicated' else 'AscendQKVParallelLinear'
            require(type(obj).__module__=='vllm_ascend.ops.linear' and type(obj).__name__==expected,'PROJECTION_CLASS_REQUIRED')
            require(getattr(obj,'_chunk_size',0)==0 and getattr(obj,'custom_op',None) is None,'CHUNK_CUSTOM_UNREVIEWED')
            if kind=='QKV':require(getattr(obj,'tp_size',None)==tp_group.world_size and getattr(obj,'tp_rank',None)==tp_group.rank_in_group and getattr(obj,'gather_output',None) is False,'ACTUAL_TP_REQUIRED')
            bound(registry,obj,'forward');outer=obj.quant_method;scheme=outer.quant_method
            require(type(scheme).__module__=='vllm_ascend.quantization.methods.w8a8.w8a8_dynamic' and type(scheme).__name__=='AscendW8A8DynamicLinearMethod' and getattr(scheme,'act_quant_type',None)==torch.int8,'W8A8_REQUIRED')
            require(id(scheme) not in schemes,'SCHEME_SHARED');schemes.add(id(scheme))
            bound(registry,outer,'apply');bound(registry,scheme,'apply');bound(registry,scheme,'prepare_input_for_overlap')
            weight=getattr(obj,'weight',None);scale=getattr(obj,'weight_scale',None)
            require(isinstance(weight,torch.Tensor) and weight.dtype==torch.int8 and weight.ndim==2 and weight.shape[0]==text.hidden_size and not weight.requires_grad,'WEIGHT_REQUIRED')
            require(isinstance(scale,torch.Tensor) and scale.dtype==torch.bfloat16 and scale.numel()==weight.shape[1] and not scale.requires_grad,'SCALE_REQUIRED')
            for tensor in (weight,scale):
                key=(str(tensor.device),tensor.untyped_storage().data_ptr());require(key not in storages,'STORAGE_SHARED');storages.add(key)
            result.append(obj)
    return result


def targets(registry,definition,pairs):
    language=getattr(registry.model,'language_model',registry.model);decoder=getattr(language,'model',language)
    expected=check(registry,decoder,registry.runner)
    require(len(pairs)==len(expected) and {id(o) for _,o in pairs}=={id(o) for o in expected},'TARGET_COHORT_CHANGED')
