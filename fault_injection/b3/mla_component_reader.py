"""Source-pinned dense MLA input reader; excludes output-only/dummy calls."""
import hashlib
from pathlib import Path
import sys
from .request_state_reset import require

SOURCES = {'vllm_ascend.ops.mla': '8e50611f588d54240682a6bec63d0990b4b0e61e2b52f1b074c940550e7d4c76', 'vllm_ascend.attention.mla_v1': '67b4479cca16fd164b33b91b2fa4f48e95f2474720e484abdf3b3897a8ea1545', 'vllm_ascend.core.kv_cache_interface': '8d5bcae493f487a8fdd664728f7eceb895c8deeb779ddbe5566a4944de1f958d', 'vllm.model_executor.layers.attention.mla_attention': '5d757540ee25d6a7e2c1cf9d348f987148d3eb14d569d5abcc9a8714535f8b46'}

NEW_IMAGE_SOURCES = {'vllm_ascend.ops.mla': 'ddd0e36e7afd4d25f86ec217596c6d70587b4c45a4bd3c11a1fbf14f281571c5', 'vllm_ascend.attention.mla_v1': 'acec3a08b9f1d23ff0a45238bc1707dcdd91e5860e1320a7fd0c5d3574fc19c7', 'vllm_ascend.core.kv_cache_interface': '320b4faf3c2ccaefa9f17af43ca0184be6ce62ab17c890758e90fdd427a64580', 'vllm.model_executor.layers.attention.mla_attention': '9c221b98cda8bd195a3dae219cfc85bbfa5c6a59eab310db21b3b42f3c799e3d'}


def source_proof(runtime,profile="026"):
    required = SOURCES if profile=="026" else NEW_IMAGE_SOURCES if profile=="030" else None
    require(required is not None,"P3_MLA_SOURCE_PROFILE_REQUIRED")
    cache=getattr(runtime,'mla_component_source_cache',None)
    if cache is None:cache=runtime.mla_component_source_cache={}
    result={}
    for name,expected in required.items():
        module=sys.modules.get(name);path=getattr(module,'__file__',None)
        key=(id(module),path,expected)
        if key not in cache:
            try:cache[key]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except (OSError,TypeError):cache[key]=None
        require(cache[key]==expected,'P3_MLA_SOURCE_UNREVIEWED:'+name)
        result[name]=expected
    return result

def exact(value,module,name):
    return type(value) is getattr(sys.modules.get(module),name,None)

def dense_layer(owner,profile='026'):
    owner_module,owner_class=(('vllm.model_executor.layers.attention.mla_attention','MLAAttention') if profile=='026' else ('vllm_ascend.attention.mla_v1','AscendMLAAttention'))
    require(exact(owner,owner_module,owner_class),
            'P3_MLA_OWNER_UNREVIEWED')
    require(exact(owner.impl,'vllm_ascend.attention.mla_v1','AscendMLAImpl'),
            'P3_MLA_IMPL_UNREVIEWED')
    require(owner.use_sparse is False and not owner.impl.fa_quant_layer
            and not owner.impl.enable_mlapo,'P3_MLA_BRANCH_UNREVIEWED')
    if profile=='030':
        method=getattr(owner.impl,'forward',None)
        require(getattr(method,'__self__',None) is owner.impl and
                getattr(method,'__func__',None) is getattr(type(owner.impl),'forward',None)
                and callable(method),'P3_MLA_FORWARD_BINDING_CHANGED')

def numeric_arguments(runtime,arguments,metadata,*,layers=None):
    import torch
    if set(arguments)=={'hidden_states','need_gather_q_kv','output','layer_name'}:
        profile='026'
        if type(arguments['need_gather_q_kv']) is not bool:return None
    elif set(arguments)=={'hidden_states','output','layer_name'}:profile='030'
    else:return None
    if not isinstance(arguments['layer_name'],str):return None
    try:
        source_proof(runtime,profile)
        wrapper=runtime.runner.compilation_config.static_forward_context[arguments['layer_name']]
        require(exact(wrapper,'vllm_ascend.ops.mla','AscendMultiHeadLatentAttention'),'P3_MLA_WRAPPER_UNREVIEWED')
        if profile=='030':
            require(isinstance(layers,dict) and layers.get(arguments['layer_name']) is wrapper,
                    'P3_MLA_FORWARD_CONTEXT_BINDING_CHANGED')
            require(wrapper.output_token_shard_size==1 and not wrapper.dcp_q_replicate_enabled,
                    'P3_MLA_OUTPUT_SHARD_UNREVIEWED')
        owner=wrapper.mla_attn;dense_layer(owner,profile)
        p=runtime.runner.vllm_config.parallel_config
        require(p.prefill_context_parallel_size==p.decode_context_parallel_size==1,'P3_MLA_CP_READER_UNREVIEWED')
        require(isinstance(metadata,dict) and owner.layer_name in metadata,'P3_MLA_DUMMY_FORWARD')
        attn=metadata[owner.layer_name]
        require(exact(attn,'vllm_ascend.attention.mla_v1','AscendMLAMetadata')
                and attn.num_actual_tokens>0,'P3_MLA_EMPTY_FORWARD')
        hidden=arguments['hidden_states'];output=arguments['output']
        require(isinstance(hidden,torch.Tensor) and isinstance(output,torch.Tensor)
                and hidden.ndim==output.ndim==2 and hidden.shape[1]==wrapper.hidden_size
                and hidden.dtype==output.dtype and hidden.numel()>0,'P3_MLA_INPUT_LAYOUT')
        require(hidden.untyped_storage().data_ptr()!=output.untyped_storage().data_ptr(),'P3_MLA_OUTPUT_ALIAS')
        return (hidden,)  # output is mutated; it is never an input consumer.
    except (ValueError,AttributeError,KeyError,TypeError):return None

def select(runtime,schema,args,kwargs):
    from .reviewed_component_readers import select as previous
    if schema.name=='vllm::moe_forward_shared':
        from .moe_component_reader import select as moe_select
        return moe_select(runtime,schema,args,kwargs)
    if schema.name!='vllm::mla_forward':return previous(runtime,schema,args,kwargs)
    arguments={field.name:value for field,value in zip(schema.arguments,args)}
    arguments.update(kwargs)
    try:
        from vllm.forward_context import get_forward_context
        context=get_forward_context();metadata=context.attn_metadata
    except (ImportError,AttributeError,AssertionError,RuntimeError):return None
    return numeric_arguments(runtime,arguments,metadata,layers=getattr(context,'no_compile_layers',None))
