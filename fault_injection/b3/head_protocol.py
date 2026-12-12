"""Reviewed ordinary GLM head composition; no sampling or parameter writes."""
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_HEAD_'+code)


def check(registry,model,runner,*,tp_group=None,ascend_config=None,model_root=None,state_resolver=None):
    require(runner is not None,'RUNNER_REQUIRED')
    cfg=getattr(runner,'vllm_config',None);parallel=getattr(cfg,'parallel_config',None)
    require(parallel is not None and all(getattr(parallel,n,None)==1 for n in
        ('pipeline_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_COMPOSITION_REQUIRED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    require(getattr(runner,'batch_sharder',None) is None,'BATCH_SHARDER_UNREVIEWED')
    head=getattr(model,'lm_head',None);processor=getattr(model,'logits_processor',None)
    require(head is not None and processor is not None,'REAL_COMPONENTS_REQUIRED')
    require(getattr(getattr(model,'config',None),'tie_word_embeddings',None) is False,'UNTIED_HEAD_REQUIRED')
    import torch
    head_dtype=getattr(processor,'head_dtype',None)
    model_dtype=getattr(getattr(cfg,'model_config',None),'dtype',None)
    # The reviewed processor delegates to quant_method.apply for None OR a
    # head dtype equal to the hidden-state dtype; cross-dtype projection stays closed.
    require(getattr(processor,'logits_as_input',None) is False and
            (head_dtype is None or head_dtype==model_dtype==torch.bfloat16),'DIRECT_PROJECTION_REQUIRED')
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
    if registry.rules['profile'] in ('qwen4','v4_a3_v1'):
        require(getattr(getattr(head,'parallel_mode',None),'name',None)=='STANDARD','STANDARD_TP_REQUIRED')
        require(all(getattr(head,n,None) is None for n in ('token_exchange_group','output_gather_group')),'COMPOSED_HEAD_UNREVIEWED')
        # The pinned STANDARD plan sets output_reduce_group to the actual TP
        # group (used by embeddings); it does not compose extra logits groups.
        reduction=getattr(head,'output_reduce_group',None)
        require(reduction is None or reduction is tp_group,'COMPOSED_HEAD_UNREVIEWED')
        if registry.rules['profile']=='v4_a3_v1':
            # The V1 runner directly invokes compute_logits. There is no V2 ModelState.
            require(reduction is tp_group,'STANDARD_REDUCTION_REQUIRED')
            return
        state=getattr(runner,'model_state',None)
        expected_root=model if model_root is None else model_root
        if state_resolver is None:
            from vllm_ascend.worker.v2.model_states import _resolve_ascend_model_state_cls
            state_resolver=_resolve_ascend_model_state_cls
        registry.source(state_resolver)
        allowed={'vllm_ascend.worker.v2.model_states.default.AscendModelState'} if model_root is None else {
            'vllm_ascend.worker.v2.model_states.mamba_hybrid.AscendMambaHybridModelState',
            'vllm.models.qwen4_exp.amd.model_state.Qwen4ExpModelState'}
        require(type(state).__module__+'.'+type(state).__name__ in allowed,'MODEL_STATE_ADAPTER_REQUIRED')
        require(type(state) is state_resolver(cfg,expected_root),'MODEL_STATE_FACTORY_CHANGED')
        import inspect
        method=getattr(state,'compute_sample_logits',None);function=getattr(method,'__func__',None)
        require(function is not None and getattr(method,'__self__',None) is state and
                function is inspect.getattr_static(type(state),'compute_sample_logits',None) and
                function.__module__=='vllm.v1.worker.gpu.model_states.interface' and
                function.__qualname__=='ModelState.compute_sample_logits','MODEL_STATE_LOGITS_OVERRIDE')
        require(getattr(state,'model',None) is (model if model_root is None else model_root),'MODEL_STATE_BINDING_CHANGED')
        registry.source(type(state));registry.source(state.compute_sample_logits)
    else:
        require(getattr(head,'comm_group',None) is tp_group,'STANDARD_TP_REQUIRED')
        if ascend_config is None:
            from vllm_ascend.ascend_config import get_ascend_config
            ascend_config=get_ascend_config()
        require(getattr(ascend_config,'enable_reduce_sample',None) is False,'REDUCE_SAMPLE_UNREVIEWED')


def check_wrapped(registry,model,runner,**kwargs):
    """A reviewed Qwen wrapper owns ModelState; its language child owns the head."""
    import inspect
    outer=registry.model
    require(outer is not model and getattr(outer,'language_model',None) is model,'WRAPPER_CHILD_CHANGED')
    for obj in (outer,model):
        method=getattr(obj,'compute_logits',None)
        function=getattr(method,'__func__',None)
        declared=inspect.getattr_static(type(obj),'compute_logits',None)
        require(function is not None and getattr(method,'__self__',None) is obj and function is declared,'WRAPPER_CALLABLE_CHANGED')
        registry.source(type(obj));registry.source(function)
    check(registry,model,runner,model_root=outer,**kwargs)
