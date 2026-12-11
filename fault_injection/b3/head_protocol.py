"""Reviewed ordinary GLM head composition; no sampling or parameter writes."""
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_HEAD_'+code)


def check(registry,model,runner,*,tp_group=None,ascend_config=None):
    require(runner is not None,'RUNNER_REQUIRED')
    cfg=getattr(runner,'vllm_config',None);parallel=getattr(cfg,'parallel_config',None)
    require(parallel is not None and all(getattr(parallel,n,None)==1 for n in
        ('pipeline_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_COMPOSITION_REQUIRED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    require(getattr(runner,'batch_sharder',None) is None,'BATCH_SHARDER_UNREVIEWED')
    head=getattr(model,'lm_head',None);processor=getattr(model,'logits_processor',None)
    require(head is not None and processor is not None,'REAL_COMPONENTS_REQUIRED')
    require(getattr(getattr(model,'config',None),'tie_word_embeddings',None) is False,'UNTIED_HEAD_REQUIRED')
    require(getattr(processor,'logits_as_input',None) is False and getattr(processor,'head_dtype',None) is None,'DIRECT_PROJECTION_REQUIRED')
    require(getattr(processor,'soft_cap',None) is None and getattr(processor,'scale',None)==1.0,'SCORE_TRANSFORM_UNREVIEWED')
    require(getattr(processor,'use_all_gather',None) is True,'ALL_WORKER_LOGITS_REQUIRED')
    method=getattr(head,'quant_method',None)
    require(type(method).__name__=='UnquantizedEmbeddingMethod' and type(method).__module__=='vllm.model_executor.layers.vocab_parallel_embedding','UNQUANTIZED_METHOD_REQUIRED')
    for obj in (head,processor,method):registry.source(type(obj))
    require(str(getattr(getattr(head,'weight',None),'dtype',None))=='torch.bfloat16','BF16_REQUIRED')
    if tp_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        tp_group=get_tp_group()
    require(getattr(head,'tp_size',None)==tp_group.world_size and getattr(head,'tp_rank',None)==tp_group.rank_in_group,'ACTUAL_TP_SHARD_REQUIRED')
    if registry.rules['profile']=='qwen4':
        require(getattr(getattr(head,'parallel_mode',None),'name',None)=='STANDARD','STANDARD_TP_REQUIRED')
        require(all(getattr(head,n,None) is None for n in ('token_exchange_group','output_reduce_group','output_gather_group')),'COMPOSED_HEAD_UNREVIEWED')
        state=getattr(runner,'model_state',None)
        require(type(state).__name__=='DefaultModelState' and type(state).__module__=='vllm.v1.worker.gpu.model_states.default','DEFAULT_MODEL_STATE_REQUIRED')
        require(getattr(state,'model',None) is model,'MODEL_STATE_BINDING_CHANGED')
        registry.source(type(state));registry.source(state.compute_sample_logits)
    else:
        require(getattr(head,'comm_group',None) is tp_group,'STANDARD_TP_REQUIRED')
        if ascend_config is None:
            from vllm_ascend.ascend_config import get_ascend_config
            ascend_config=get_ascend_config()
        require(getattr(ascend_config,'enable_reduce_sample',None) is False,'REDUCE_SAMPLE_UNREVIEWED')
