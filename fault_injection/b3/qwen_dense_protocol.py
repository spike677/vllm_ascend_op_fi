"""Resolve the source-reviewed dense Qwen decoder branches before injection."""
import inspect
import torch
from .unreviewed_path import UnreviewedPath


def require(ok, code):
    if not ok: raise UnreviewedPath('M2_QWEN_DENSE_'+code)


def bound(registry,obj,method,module,qualname):
    fn=getattr(obj,method,None);raw=getattr(fn,'__func__',None)
    require(getattr(fn,'__self__',None) is obj and raw is not None and
            raw is inspect.getattr_static(type(obj),method,None),'CALLABLE_CHANGED')
    require(raw.__module__==module and raw.__qualname__==qualname,'CALLABLE_IMPLEMENTATION_CHANGED')
    registry.source(type(obj));registry.source(raw)
    return raw


def check(registry,decoder,runner,*,activation=False):
    cfg=getattr(runner,'vllm_config',None);mc=getattr(cfg,'model_config',None)
    pc=getattr(cfg,'parallel_config',None);text=getattr(decoder,'config',None)
    require(getattr(mc,'enforce_eager',None) is True and getattr(mc,'dtype',None)==torch.bfloat16,'EAGER_BF16_REQUIRED')
    require(pc is not None and all(getattr(pc,n,None)==1 for n in ('pipeline_parallel_size','data_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_BRANCH_UNREVIEWED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    require(getattr(text,'model_type',None)=='qwen3_5_text' and getattr(text,'hidden_act',None)=='silu','DENSE_CONFIG_REQUIRED')
    require(not getattr(decoder,'aux_hidden_state_layers',()) and not getattr(decoder,'use_sequence_parallel',False),'EXTRA_CONSUMER_UNREVIEWED')
    layers=list(getattr(decoder,'layers',[]));n=getattr(text,'num_hidden_layers',None)
    require(bool(layers) and n==len(layers) and getattr(decoder,'start_layer',None)==0 and getattr(decoder,'end_layer',None)==n,'FULL_LAYER_SET_REQUIRED')
    profile=registry.rules.get('profile');require(profile in ('026','qwen4'),'IMAGE_UNREVIEWED')
    layer_module='vllm.model_executor.models.qwen3_next' if profile=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5'
    layer_method='Qwen3NextDecoderLayer.forward' if profile=='026' else 'AscendQwen3_5DecoderLayer.forward'
    mlp_module='vllm.model_executor.models.'+('qwen2_moe' if profile=='026' else 'qwen3_moe')
    mlp_class='Qwen2MoeMLP' if profile=='026' else 'Qwen3MoeMLP'
    for layer in layers:
        require(type(layer).__module__=='vllm.model_executor.models.qwen3_5' and type(layer).__name__=='Qwen3_5DecoderLayer','LAYER_IMPLEMENTATION_CHANGED')
        require(getattr(layer,'use_attn_reduce_scatter_for_moe',None) is False and getattr(layer,'layer_scale',None) is False,'LAYER_BRANCH_UNREVIEWED')
        require(getattr(layer,'layer_type',None) in ('full_attention','linear_attention'),'ATTENTION_BRANCH_UNREVIEWED')
        bound(registry,layer,'forward',layer_module,layer_method)
        mlp=getattr(layer,'mlp',None)
        require(type(mlp).__module__==mlp_module and type(mlp).__name__==mlp_class,'MLP_IMPLEMENTATION_CHANGED')
        require(getattr(mlp,'expert_gate',None) is None,'EXPERT_GATE_UNREVIEWED')
        fn=bound(registry,mlp,'forward',mlp_module,mlp_class+'.forward')
        if activation and profile=='qwen4':
            from vllm.model_executor.layers.fusion import fused_act_quant,quant_activation
            helper=fn.__globals__.get('maybe_fused_act_quant')
            require(helper is fused_act_quant.maybe_fused_act_quant,'ACTIVATION_HELPER_CHANGED')
            require(helper.__globals__.get('get_input_quant_key') is quant_activation.get_input_quant_key,'ACTIVATION_SELECTOR_CHANGED')
            registry.source(helper);registry.source(quant_activation.get_input_quant_key)
            require(quant_activation.get_input_quant_key(mlp.down_proj) is None,'FUSED_ACTIVATION_BOUNDARY_UNREVIEWED')
