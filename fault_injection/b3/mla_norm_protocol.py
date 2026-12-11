"""Bind the reviewed MLA decoder Norm branch before any output replacement."""
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_MLA_NORM_'+code)


def check(registry,decoder,runner):
    cfg=getattr(runner,'vllm_config',None);parallel=getattr(cfg,'parallel_config',None)
    require(getattr(getattr(cfg,'model_config',None),'enforce_eager',None) is True,'EAGER_REQUIRED')
    require(getattr(getattr(cfg,'model_config',None),'use_mla',None) is True,'MLA_BRANCH_REQUIRED')
    require(parallel is not None and all(getattr(parallel,n,None)==1 for n in
        ('pipeline_parallel_size','data_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_BRANCH_UNREVIEWED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    layers=list(getattr(decoder,'layers',[]));require(bool(layers),'DECODER_LAYERS_REQUIRED')
    profile={'026':'026','qwen4':'030'}.get(registry.rules.get('profile'))
    require(profile is not None,'IMAGE_ADAPTER_REQUIRED')
    from .mla_component_reader import source_proof,dense_layer,exact
    source_proof(registry,profile)
    for layer in layers:
        require(getattr(layer,'use_mha',None) is False and getattr(layer,'use_sequence_parallel_moe',None) is False,'SEQUENCE_BRANCH_UNREVIEWED')
        wrapper=getattr(getattr(layer,'self_attn',None),'mla_attn',None)
        require(exact(wrapper,'vllm_ascend.ops.mla','AscendMultiHeadLatentAttention'),'WRAPPER_REQUIRED')
        registry.source(type(wrapper));owner=getattr(wrapper,'mla_attn',None)
        dense_layer(owner,profile)
        if profile=='030':
            require(wrapper.output_token_shard_size==1 and not wrapper.dcp_q_replicate_enabled,'OUTPUT_SHARD_UNREVIEWED')
