"""Resolve dense GLM MLP branch requirements against actual loaded objects."""
import inspect
from .unreviewed_path import UnreviewedPath


def check(registry, decoder, *, helper):
    layers=list(getattr(decoder,'layers',[]))
    if not layers:raise UnreviewedPath('M2_DENSE_MLP_LAYERS_REQUIRED')
    for layer in layers:
        mlp=getattr(layer,'mlp',None)
        if type(mlp).__module__!='vllm.model_executor.models.llama' or type(mlp).__name__!='LlamaMLP':
            raise UnreviewedPath('M2_DENSE_MLP_IMPLEMENTATION_CHANGED')
        registry.source(type(mlp))
        fn=getattr(mlp,'forward',None)
        if getattr(fn,'__self__',None) is not mlp or getattr(fn,'__func__',None) is not inspect.getattr_static(type(mlp),'forward',None):
            raise UnreviewedPath('M2_DENSE_MLP_FORWARD_CHANGED')
        registry.source(fn.__func__)
        down=getattr(mlp,'down_proj',None);method=getattr(down,'quant_method',None)
        if type(method).__name__!='AscendUnquantizedLinearMethod' or getattr(down,'quant_config',None) is not None:
            raise UnreviewedPath('M2_DENSE_MLP_UNQUANTIZED_REQUIRED')
        registry.source(type(method))
        if getattr(down,'_input_quant_key',None) is not None:
            raise UnreviewedPath('M2_DENSE_MLP_FUSED_ACT_QUANT_REVIEW_REQUIRED')
        if helper:
            from vllm.model_executor.layers.fusion import fused_act_quant,quant_activation
            actual=fn.__func__.__globals__.get('maybe_fused_act_quant')
            if actual is not fused_act_quant.maybe_fused_act_quant:
                raise UnreviewedPath('M2_DENSE_MLP_HELPER_CHANGED')
            registry.source(actual);registry.source(quant_activation.get_input_quant_key)
            if actual.__globals__.get('get_input_quant_key') is not quant_activation.get_input_quant_key:
                raise UnreviewedPath('M2_DENSE_MLP_QUANT_SELECTOR_CHANGED')
            if quant_activation.get_input_quant_key(down) is not None:
                raise UnreviewedPath('M2_DENSE_MLP_INPUT_QUANT_KEY_CHANGED')
