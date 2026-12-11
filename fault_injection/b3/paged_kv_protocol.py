"""Deployment predicates for the reviewed ordinary causal KV composition."""
from .unreviewed_path import UnreviewedPath


def require(ok, code):
    if not ok:raise UnreviewedPath('M2_PAGED_KV_'+code)


def check(registry, decoder):
    layers=list(getattr(decoder,'layers',[]))
    require(bool(layers),'LAYERS_REQUIRED')
    for layer in layers:
        attn=getattr(getattr(layer,'self_attn',None),'attn',None)
        impl=getattr(attn,'impl',None)
        require(impl is not None,'BACKEND_REQUIRED')
        registry.source(type(impl))
        config=getattr(impl,'vllm_config',None)
        require(config is not None,'CONFIG_REQUIRED')
        model=getattr(config,'model_config',None)
        parallel=getattr(config,'parallel_config',None)
        cache=getattr(config,'cache_config',None)
        require(getattr(model,'enforce_eager',None) is True,'EAGER_REQUIRED')
        require(parallel is not None and all(getattr(parallel,n,None)==1 for n in
            ('pipeline_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_COMPOSITION_REQUIRED')
        require(getattr(cache,'enable_prefix_caching',None) is False,'PREFIX_REUSE_UNREVIEWED')
        require(getattr(config,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
        require(getattr(config,'kv_transfer_config',None) is None,'EXTERNAL_CACHE_OWNER_UNREVIEWED')
        require(getattr(impl,'pcp_enabled',False) is False,'PCP_UNREVIEWED')
        kind=getattr(impl,'attn_type',None)
        require(getattr(kind,'value',kind)=='decoder','CAUSAL_DECODER_REQUIRED')
        require(getattr(impl,'sliding_window',None) is None and getattr(impl,'sinks',None) is None,'WINDOW_OR_SINK_UNREVIEWED')
        require(getattr(impl,'kv_sharing_target_layer_name',None) is None,'SHARED_CACHE_UNREVIEWED')
        # Storage, slot ownership and writer generations are checked by the
        # existing live provider after warmup, not guessed from configuration.
