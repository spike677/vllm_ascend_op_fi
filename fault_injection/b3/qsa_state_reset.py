"""QSA side-cache reset, reviewed against the archived new-image sources.

Uses the same two-phase drain/prefix-invalidation/zero proof as the existing
adapter. Kept separate so the r8f reset implementation remains byte-identical.
Circular and compressed caches are accepted only for their exact QSA owners,
source identities, non-speculative CP1 layout and framework-owned pool views.
"""
import hashlib
from pathlib import Path
import sys
from .request_state_reset import require, flatten, verify_sources as base_sources

QSA_SOURCES = {
    'vllm.models.qwen4_exp.common.qsa_indexer': 'c22cccf9673909554ebe932ab62d4baa2440010fa104fcb933f0db4573950fb4',
    'vllm_ascend.models.qwen4_exp.qsa': '41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f',
}
QSA_SPECS = {
    ('vllm_ascend.core.kv_cache_compat', 'CircularBufferSpec'),
    ('vllm.v1.kv_cache_interface', 'MLAAttentionSpec'),
}
QSA_OWNERS = {
    'CircularBufferSpec': ('vllm.models.qwen4_exp.common.qsa_indexer', 'QSARawKeyCache'),
    'MLAAttentionSpec': ('vllm_ascend.models.qwen4_exp.qsa', 'AscendQSACompressedKeyCache'),
}


def verify_sources(runtime):
    result=base_sources(runtime)
    require(type(runtime.runner).__module__ == 'vllm_ascend.worker.v2.model_runner',
            'P3_QSA_STATE_RUNNER_UNREVIEWED')
    for name,expected in QSA_SOURCES.items():
        path=getattr(sys.modules.get(name), '__file__', None)
        require(bool(path), 'P3_QSA_STATE_SOURCE_MISSING:'+name)
        actual=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        require(actual==expected, 'P3_QSA_STATE_SOURCE_CHANGED:'+name)
        result[name]=actual
    return result


def review_qsa_cache(owner, spec, cfg):
    import torch
    spec_module=sys.modules.get(type(spec).__module__)
    require(getattr(spec_module,type(spec).__name__,None) is type(spec),
            'P3_QSA_STATE_SPEC_CLASS')
    mod,name=QSA_OWNERS[type(spec).__name__]
    require(type(owner) is getattr(sys.modules.get(mod), name, None),
            'P3_QSA_STATE_OWNER_UNREVIEWED')
    parallel=cfg.parallel_config
    require(parallel.prefill_context_parallel_size==1 and parallel.decode_context_parallel_size==1,
            'P3_QSA_STATE_CP_RESET_UNREVIEWED')
    require(getattr(cfg,'num_speculative_tokens',0)==0, 'P3_QSA_STATE_SPECULATIVE')
    tensor=owner.kv_cache
    require(isinstance(tensor,torch.Tensor) and tensor.ndim==4 and tensor.shape[2]==1
            and tensor.shape[3]==owner.head_size==spec.head_size
            and tensor.dtype==owner.dtype==spec.dtype
            and tensor.dtype in (torch.bfloat16,torch.float16)
            and spec.num_kv_heads==1, 'P3_QSA_STATE_LAYOUT')
    ratio=owner.compress_ratio
    require(type(ratio) is int and ratio>0 and owner.cache_config.block_size%ratio==0,
            'P3_QSA_STATE_COMPRESSION')
    if type(spec).__name__=='CircularBufferSpec':
        require(spec.block_size==ratio and tensor.shape[1]==ratio
                and spec.tokens_per_state==1 and spec.head_size_v==0,
                'P3_QSA_STATE_RING_GEOMETRY')
        key=owner.key_head_size
        require(0<key<=owner.head_size, 'P3_QSA_STATE_KEY_WIDTH')
        if owner.cache_rope_positions:
            require(tensor.dtype==torch.bfloat16 and owner.rope_position_offset==(key+3)//4*4
                    and owner.head_size==owner.rope_position_offset+12,
                    'P3_QSA_STATE_POSITION_LAYOUT')
        else:
            require(owner.head_size==key, 'P3_QSA_STATE_KEY_WIDTH')
    else:
        require(spec.tokens_per_state==ratio
                and getattr(spec.cache_role,'name',None)=='INDEXER'
                and tensor.shape[1]>0 and spec.block_size%ratio==0,
                'P3_QSA_STATE_COMPRESSED_GEOMETRY')
        # Kernel page size can differ from the scheduler block size. The bound
        # view and pool ownership prove the bytes; do not assume token pages.


def prepare(runtime):
    import torch
    runner = runtime.runner
    require(runtime.owner is None and not runtime.in_step, 'P3_STATE_INJECTOR_OR_STEP_ACTIVE')
    runtime.runner_adapter.require_idle()
    cfg = runner.vllm_config
    require(cfg.model_config.enforce_eager is True, 'P3_STATE_EAGER_REQUIRED')
    require(cfg.speculative_config is None, 'P3_STATE_SPECULATIVE_RESET_UNIMPLEMENTED')
    require(runner.cache_config.cache_dtype in ('auto', 'bfloat16', 'float16'), 'P3_STATE_CACHE_DTYPE_UNREVIEWED')
    groups = runner.kv_cache_config.kv_cache_groups
    context = runner.compilation_config.static_forward_context
    require(bool(groups), 'P3_STATE_CACHE_GROUPS_MISSING')
    bound = []
    names = []
    for group in groups:
        require(not getattr(group, 'is_eagle_group', False), 'P3_STATE_DRAFT_GROUP_UNIMPLEMENTED')
        require(not getattr(group, 'host_resident', False)
            and getattr(group, 'role', 'default') == 'default', 'P3_STATE_GROUP_ROLE_UNREVIEWED')
        specs = getattr(group, 'kv_cache_specs', None)
        if isinstance(specs, dict):
            # Reviewed new KVCacheGroup owns the layer->spec mapping directly.
            require(set(specs) == set(group.layer_names), 'P3_STATE_SPEC_LAYER_SET')
            spec = None
        else:
            spec = getattr(group, 'kv_cache_spec', None)
            require(spec is not None, 'P3_STATE_GROUP_LAYOUT_UNREVIEWED')
            specs = getattr(spec, 'kv_cache_specs', None)
        for name in group.layer_names:
            item = specs[name] if isinstance(specs, dict) else spec
            key = (type(item).__module__, type(item).__name__)
            is_qsa = key in QSA_SPECS
            if is_qsa:
                require(name in context, 'P3_STATE_FORWARD_CONTEXT_MISSING')
                review_qsa_cache(context[name], item, cfg)
            require(is_qsa or key in {('vllm.v1.kv_cache_interface', 'FullAttentionSpec'),
                ('vllm.v1.kv_cache_interface', 'MambaSpec'),
                ('vllm_ascend.core.kv_cache_compat', 'FullAttentionSpec'),
                ('vllm_ascend.core.kv_cache_compat', 'LegacyMambaSpec')},
                'P3_STATE_SPEC_UNREVIEWED:' + '.'.join(key))
            require(not getattr(item, 'is_draft', False)
                and not getattr(item, 'num_speculative_blocks', 0)
                and not getattr(item, 'num_prefill_checkpoint_blocks', 0)
                and getattr(item, 'sliding_window', None) is None
                and getattr(item, 'attention_chunk_size', None) is None
                and not getattr(item, 'non_causal', False)
                and not getattr(item, 'non_causal_multi_token_decode', False),
                'P3_STATE_SPEC_FEATURE_UNREVIEWED')
            require(name in context, 'P3_STATE_FORWARD_CONTEXT_MISSING')
            values = flatten(context[name].kv_cache)
            require(values and all(t.numel() > 0 for t in values), 'P3_STATE_EMPTY_BINDING')
            names.append(name)
            bound.extend(values)
    require(len(names) == len(set(names)), 'P3_STATE_DUPLICATE_LAYER')
    # Every live view must be owned by the framework's pool, and no storage may
    # alias a parameter. All checks run before the first write.
    pool = flatten(runner.kv_caches)
    pool_storage = {t.untyped_storage().data_ptr() for t in pool}
    parameters = {t.untyped_storage().data_ptr() for t in runtime.model.parameters()}
    require({t.untyped_storage().data_ptr() for t in bound} == pool_storage, 'P3_STATE_POOL_OWNERSHIP')
    require(not pool_storage.intersection(parameters), 'P3_STATE_PARAMETER_ALIAS')
    require(all(t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not t.requires_grad for t in bound), 'P3_STATE_TENSOR_LAYOUT_UNREVIEWED')
    return names, bound


def reset(runtime, payload):
    import torch
    require(set(payload) in ({'boot_ids', 'prefix_reset_confirmed', 'phase'},
                            {'boot_ids', 'prefix_reset_confirmed', 'phase', 'tokens'})
        and payload['prefix_reset_confirmed'] is True
        and set(payload['boot_ids']) == {str(r) for r in runtime.group.members}
        and payload['boot_ids'][str(runtime.rank)] == runtime.boot_id, 'P3_STATE_RESET_IDENTITY')
    sources = verify_sources(runtime)
    names, views = prepare(runtime)
    identity = tuple((id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride())) for t in views)
    if payload['phase'] == 'prepare':
        import uuid
        token = uuid.uuid4().hex
        runtime.request_state_reset_prepared = (token, identity)
        return dict(rank=runtime.rank, boot_id=runtime.boot_id, prepared=True,
                    token=token, layers=names, sources=sources)
    require(payload['phase'] == 'commit' and set(payload.get('tokens', {})) == {str(r) for r in runtime.group.members},
            'P3_STATE_RESET_ALL_PREPARES_REQUIRED')
    require(getattr(runtime, 'request_state_reset_prepared', None) ==
            (payload['tokens'][str(runtime.rank)], identity), 'P3_STATE_RESET_PREPARE_CHANGED')
    runtime.request_state_reset_prepared = None
    runtime.fence()
    try:
        with torch.inference_mode():
            for tensor in views:
                tensor.zero_()
        runtime.fence()
        require(all(int(torch.count_nonzero(t).item()) == 0 for t in views), 'P3_STATE_ZERO_VERIFICATION_FAILED')
    except Exception:
        runtime.quarantined = True
        raise
    return dict(rank=runtime.rank, boot_id=runtime.boot_id, request_state_resolved=True,
        evidence=dict(mode='STATE_RESET', layers=names, views=len(views),
            logical_bytes=sum(t.numel()*t.element_size() for t in views),
            all_views_zero_verified=True, sources=sources,
            prefix_invalidated=True, old_snapshot_written=False))
