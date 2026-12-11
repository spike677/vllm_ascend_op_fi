"""Reset source-reviewed dense MLA storage after scheduler drain.

This clears request-owned storage, never writes an old snapshot. Unreviewed
cache specifications or speculative state require whole-instance recovery.
"""
import hashlib
import inspect
from pathlib import Path
import sys

from .request_state_reset import require, verify_sources as base_sources
from .mla_component_reader import source_proof, exact, dense_layer

def verify_sources(runtime,profile="026"):
    result=base_sources(runtime);result.update(source_proof(runtime,profile));return result

def review_mla(owner,spec,cfg,profile="026"):
    import torch
    require(exact(spec,'vllm_ascend.core.kv_cache_interface','AscendMLAAttentionSpec'),
            'P3_MLA_SPEC_CLASS')
    dense_layer(owner,profile)
    p=cfg.parallel_config
    require(p.prefill_context_parallel_size==p.decode_context_parallel_size==1,'P3_MLA_CP_RESET_UNREVIEWED')
    require(profile in ("026","030"),"P3_MLA_RESET_PROFILE")
    if profile=="030":
        require(spec.tokens_per_state==1 and spec.model_version is None
                and not spec.cache_sparse_sfa_turboquant and not spec.cache_sparse_sfa_hif8
                and not spec.indexes_kv_by_block_stride and spec.cache_role is None
                and spec.num_heads==1 and spec.state_content_bytes is None
                and getattr(spec.kv_quant_mode,"name",None)=="NONE",
                "P3_MLA_NEW_CACHE_FEATURE_UNREVIEWED")
        require(spec.kv_lora_rank==owner.kv_lora_rank and spec.qk_rope_head_dim==owner.qk_rope_head_dim,
                "P3_MLA_NEW_SPEC_OWNER_GEOMETRY")
    ratio=spec.compress_ratio if profile=="026" else spec.tokens_per_state
    require(spec.scale_dim==0 and not spec.cache_sparse_sfa_c8 and not spec.store_on_host
            and ratio==1 and spec.num_kv_heads==1,'P3_MLA_CACHE_FEATURE_UNREVIEWED')
    require(isinstance(owner.kv_cache,(tuple,list)) and len(owner.kv_cache)==2,'P3_MLA_CACHE_PAIR')
    key,rope=owner.kv_cache
    require(all(isinstance(t,torch.Tensor) and t.ndim==4 and t.dtype==spec.dtype
                and t.dtype in (torch.float16,torch.bfloat16) for t in (key,rope)), 'P3_MLA_CACHE_DTYPE')
    require(key.shape[:3]==rope.shape[:3] and key.shape[0]>0 and key.shape[1]>0
            and spec.block_size%key.shape[1]==0 and key.shape[2]==1
            and key.shape[3]==owner.kv_lora_rank and rope.shape[3]==owner.qk_rope_head_dim
            and key.shape[3]+rope.shape[3]==spec.head_size==owner.head_size,'P3_MLA_CACHE_GEOMETRY')


def flatten(value):
    import torch
    if isinstance(value, torch.Tensor):
        return [value]
    require(isinstance(value, (tuple, list)), 'P3_STATE_CACHE_CONTAINER_UNREVIEWED')
    return [t for child in value for t in flatten(child)]


def prepare(runtime,profile="026"):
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
            if key == ('vllm_ascend.core.kv_cache_interface', 'AscendMLAAttentionSpec'):
                require(name in context, 'P3_STATE_FORWARD_CONTEXT_MISSING')
                review_mla(context[name],item,cfg,profile)
            require(key in {('vllm_ascend.core.kv_cache_interface', 'AscendMLAAttentionSpec'),
                ('vllm.v1.kv_cache_interface', 'FullAttentionSpec'),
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


def reset(runtime, payload, *, profile="026"):
    import torch
    require(set(payload) in ({'boot_ids', 'prefix_reset_confirmed', 'phase'},
                            {'boot_ids', 'prefix_reset_confirmed', 'phase', 'tokens'})
        and payload['prefix_reset_confirmed'] is True
        and set(payload['boot_ids']) == {str(r) for r in runtime.group.members}
        and payload['boot_ids'][str(runtime.rank)] == runtime.boot_id, 'P3_STATE_RESET_IDENTITY')
    sources = verify_sources(runtime,profile)
    names, views = prepare(runtime,profile)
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
