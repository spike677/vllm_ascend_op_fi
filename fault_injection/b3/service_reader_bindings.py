"""Reviewed reader bindings for the installed adapters.

A semantic role can have different concrete readers. These are names at
the binding boundary. Actual reads still need per-call witnesses.
"""
from types import MappingProxyType


# A common reader is also available to adapters that check a common
# interface before resolving the model. Split readers require a model.
_COMMON = MappingProxyType({
    'quantized_product': 'npu_quant_matmul',
    'combine_selected_experts': 'npu_moe_token_unpermute',
    'combine_weighted_experts': 'npu_moe_token_unpermute',
    'gather_vocab_shards': 'logits_processor._gather_logits',
    'read_vocab_weights': 'torch.nn.functional.linear',
})
_BY_MODEL = MappingProxyType({
    'q4': MappingProxyType({
        'read_normalized_query': 'rotary_emb.forward',
        'read_rotated_positions': '_forward_prepared',
        'choose_random_token': 'categorical_sample',
        'read_patch_projection': 'visual.position_add',
        'read_reduced_projection': 'mlp_hyper_connection.combine_and_mix.prev_block_output',
        'read_normalized_attention': 'qsa.gate.o_proj',
        'read_attention_residual': 'mlp_hyper_connection.combine_and_mix',
        'read_accumulated_product': 'logits_processor._gather_logits',
        'read_projection_output': 'logits_processor._gather_logits',
        'read_gate_up': 'npu_swiglu',
        'read_expert_output': 'attn_hyper_connection',
        'read_paged_cache': 'generic_block_sparse_attention',
        'read_updated_state': 'causal_conv1d_update',
    }),
    'v41': MappingProxyType({
        'read_normalized_query': 'dsa_v41_forward',
        'read_rotated_positions': 'npu_sparse_flash_mla',
        'choose_random_token': 'probs.div_.argmax',
        'read_patch_projection': 'vision.blocks.0.norm1',
        'read_reduced_projection': 'hc_post.x',
        'read_normalized_attention': 'mla.inverse_rotary.project',
        'read_attention_residual': 'npu_hc_post.residual',
        'read_accumulated_product': 'wo_b.all_reduce',
        'read_projection_output': 'torch._foreach_add',
        'read_gate_up': 'npu_dequant_swiglu_quant',
        'read_expert_output': 'npu_hc_post',
        'read_paged_cache': 'npu_sparse_flash_mla',
        'read_updated_state': 'npu_sparse_flash_mla',
    }),
})


def reader_catalogue(model):
    """Concrete, registered method names. Declarations cannot install callbacks."""
    if model not in _BY_MODEL:
        raise ValueError('SERVICE_MODEL_FOR_READER')
    return {**_COMMON, **_BY_MODEL[model]}


def reader_for(consumer, model, *, selection=None):
    if selection is None and model is not None:
        from .service_model_manifest import service
        active=service()
        if active is not None and model in (active.release.profile, active.release.family):
            if consumer not in active.readers:
                raise ValueError('SERVICE_CONSUMER_NOT_BOUND')
            return active.readers[consumer]
    if selection is not None:
        if selection.profile != model:
            raise ValueError('SERVICE_MODEL_FOR_READER')
        return selection.reader(consumer)
    if model is not None and model not in _BY_MODEL:
        raise ValueError('SERVICE_MODEL_FOR_READER')
    if consumer in _COMMON:
        return _COMMON[consumer]
    if model is None:
        raise ValueError('SERVICE_MODEL_FOR_READER')
    try:
        return _BY_MODEL[model][consumer]
    except KeyError as exc:
        raise ValueError('SERVICE_CONSUMER_NOT_BOUND') from exc


GMM = 'npu_grouped_matmul'
GMM_GATE = 'grouped_matmul_swiglu_quant_v2'


def grouped_readers(fused):
    """Parallel to the ordered layer list checked by the W4A8 adapter."""
    if not fused or any(type(v) is not bool for v in fused):
        raise ValueError('SERVICE_GROUPED_BRANCH')
    return dict(w13=[GMM_GATE if v else GMM for v in fused], w2=GMM)
