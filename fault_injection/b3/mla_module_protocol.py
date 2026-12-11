"""Whole decoder module outputs on the reviewed non-SP dense MLA path."""
import inspect
import torch
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_MLA_OUTPUT_'+code)


def check(registry,decoder,runner):
    from .mla_norm_protocol import check as check_mla
    check_mla(registry,decoder,runner)
    require(getattr(runner.vllm_config.model_config,'dtype',None)==torch.bfloat16,'BF16_REQUIRED')
    layers=list(decoder.layers);config=getattr(decoder,'config',None)
    require(getattr(decoder,'start_layer',None)==0 and getattr(decoder,'end_layer',None)==len(layers) and
            getattr(config,'num_hidden_layers',None)==len(layers),'FULL_LAYER_SPAN_REQUIRED')
    require(getattr(decoder,'aux_hidden_state_layers',None)==(),'AUX_CONSUMER_UNREVIEWED')
    require(getattr(config,'llama_4_scaling',None) is None,'SCALING_BRANCH_UNREVIEWED')
    for layer in layers:
        require(type(layer).__module__=='vllm.model_executor.models.deepseek_v2' and
                type(layer).__name__=='DeepseekV2DecoderLayer','DECODER_CLASS_UNREVIEWED')
        mlp=getattr(layer,'mlp',None);attention=layer.self_attn
        require(type(mlp).__module__=='vllm.model_executor.models.deepseek_v2' and
                type(mlp).__name__ in ('DeepseekV2MLP','DeepseekV2MoE'),'MLP_CLASS_UNREVIEWED')
        require(type(attention).__module__=='vllm.model_executor.models.deepseek_v2' and
                type(attention).__name__=='DeepseekV2MLAAttention','ATTENTION_CLASS_UNREVIEWED')
        if type(mlp).__name__=='DeepseekV2MoE':
            require(getattr(mlp,'is_sequence_parallel',None) is False,'MOE_SEQUENCE_BRANCH_UNREVIEWED')
        for obj in (layer,mlp,attention):
            fn=getattr(obj,'forward',None)
            require(callable(fn) and getattr(fn,'__self__',None) is obj and
                    getattr(fn,'__func__',None) is inspect.getattr_static(type(obj),'forward',None),'CALLABLE_CHANGED')
            registry.source(type(obj));registry.source(fn)
