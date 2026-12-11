"""Exact-source MoE input consumption, without claiming row/request routing."""
import hashlib
from pathlib import Path
import sys
from .request_state_reset import require

RUNNER = 'vllm.model_executor.layers.fused_moe.runner.moe_runner'
ASCEND = 'vllm_ascend.ops.fused_moe.fused_moe'
ROUTED = 'vllm_ascend.ops.fused_moe.routed_experts'
SOURCES = {RUNNER:'44ff4bda84db9897da1703beaada559d7c2b5f7943d3c254413a237342c67a22',
           ASCEND:'a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666',
           ROUTED:'b8e1e8b222eca58de3edaa0a5f7f758b2d5bcee29538c096da7fe693f68a3147'}

def source_proof(runtime):
    cache=getattr(runtime,'moe_component_source_cache',None)
    if cache is None:cache=runtime.moe_component_source_cache={}
    for name,expected in SOURCES.items():
        module=sys.modules.get(name);path=getattr(module,'__file__',None);key=(id(module),path,expected)
        if key not in cache:
            try:cache[key]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except (OSError,TypeError):cache[key]=None
        require(cache[key]==expected,'P3_MOE_SOURCE_UNREVIEWED:'+name)

def method(owner,name):
    value=getattr(owner,name,None)
    return callable(value) and getattr(value,'__self__',None) is owner and getattr(value,'__func__',None) is getattr(type(owner),name,None)

def numeric_arguments(runtime,arguments,context):
    import torch
    if set(arguments)!={'hidden_states','router_logits','shared_experts_input','input_ids','layer_name','hidden_dim_unpadded'}:return None
    try:
        source_proof(runtime)
        module=sys.modules[RUNNER];name=arguments['layer_name']
        require(type(name) is str and module._USE_LAYERNAME is False,'P3_MOE_LAYER_NAME_FORMAT')
        if name=='from_forward_context':
            index=context.moe_layer_index;names=context.all_moe_layers
            require(type(index) is int and index>=0 and isinstance(names,(list,tuple)) and index<len(names),'P3_MOE_LAYER_INDEX')
            name=names[index] # Observe the current index; the real op advances it once.
        layer=context.no_compile_layers[name]
        require(runtime.runner.compilation_config.static_forward_context.get(name) is layer,'P3_MOE_CONTEXT_CHANGED')
        require(type(layer) is sys.modules[ASCEND].AscendMoERunner and method(layer,'_forward_impl'),'P3_MOE_RUNNER_CHANGED')
        routed=layer.routed_experts
        require(type(routed) is sys.modules[ROUTED].AscendRoutedExperts and method(routed,'forward_impl'),'P3_MOE_ROUTED_CHANGED')
        actual={id(value) for _,value in runtime.model.named_modules()}
        require(id(layer) in actual and id(routed) in actual,'P3_MOE_NOT_MODEL_MEMBER')
        parallel=runtime.runner.vllm_config.parallel_config
        require(parallel.prefill_context_parallel_size==parallel.decode_context_parallel_size==parallel.data_parallel_size==1,'P3_MOE_PARALLEL_UNREVIEWED')
        require(layer.moe_config.ep_size==1 and layer.moe_config.tp_size==2,'P3_MOE_GROUP_UNREVIEWED')
        require(arguments['input_ids'] is None and arguments['hidden_dim_unpadded']==0,'P3_MOE_BRANCH_UNREVIEWED')
        hidden=arguments['hidden_states']
        require(isinstance(hidden,torch.Tensor) and hidden.ndim==2 and hidden.shape[0]>0 and hidden.shape[1]==layer.hidden_size,'P3_MOE_INPUT_LAYOUT')
        require(isinstance(context.attn_metadata,dict) and bool(context.attn_metadata),'P3_MOE_DUMMY_FORWARD')
        return (hidden,) # Not router indices, shared outputs, or combine row ownership.
    except (ValueError,AttributeError,KeyError,TypeError,IndexError):return None

def select(runtime,schema,args,kwargs):
    if schema.name!='vllm::moe_forward_shared':return None
    arguments={field.name:value for field,value in zip(schema.arguments,args)};arguments.update(kwargs)
    try:
        from vllm.forward_context import get_forward_context
        context=get_forward_context()
    except (ImportError,AttributeError,AssertionError,RuntimeError):return None
    return numeric_arguments(runtime,arguments,context)
