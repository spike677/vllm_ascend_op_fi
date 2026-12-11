"""Last valid query row for the reviewed dense projection output."""
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_LAST_PROJECTION_'+code)


def check(registry,decoder,runner):
    from .dense_mlp_protocol import check as dense
    dense(registry,decoder,helper=registry.rules['profile']=='qwen4')
    cfg=getattr(runner,'vllm_config',None)
    require(getattr(getattr(cfg,'model_config',None),'enforce_eager',None) is True,'EAGER_REQUIRED')
    parallel=getattr(cfg,'parallel_config',None)
    require(all(getattr(parallel,n,None)==1 for n in ('pipeline_parallel_size','prefill_context_parallel_size','decode_context_parallel_size','data_parallel_size')),'PARALLEL_ROW_JOIN_REQUIRED')
    require(getattr(getattr(cfg,'scheduler_config',None),'max_num_seqs',None)==1,'SINGLE_REQUEST_REQUIRED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_ROW_JOIN_REQUIRED')


def validate_frame(runtime,site,value,*,context=None):
    require(value.ndim==2 and value.shape[0]>0,'OUTPUT_ROWS_REQUIRED')
    require(len(runtime.request_ids)==1,'SINGLE_LIVE_REQUEST_REQUIRED')
    require(site.endswith('.mlp.down_proj'),'TARGET_CHANGED')
    target=site.removesuffix('.mlp.down_proj')+'.self_attn.attn'
    attn=runtime.modules.get(target)
    require(attn is not None,'ATTENTION_SIBLING_MISSING')
    if context is None:
        from vllm.forward_context import get_forward_context
        context=get_forward_context()
    metadata=getattr(context,'attn_metadata',None)
    require(isinstance(metadata,dict) and target in metadata,'LAYER_METADATA_REQUIRED')
    info=metadata[target];query=getattr(info,'actual_seq_lengths_q',None)
    require(type(query) is list and len(query)==1 and type(query[0]) is int,'QUERY_BOUNDARIES_REQUIRED')
    require(query[0]==value.shape[0] and getattr(info,'num_actual_tokens',None)==value.shape[0],'PADDED_OR_FOREIGN_ROWS')
    # Read only host metadata. The existing primitive can now use [-1]; no
    # replay, device synchronization or changing a padded tail into a target.
