"""Ascend950 device dispatch. No backend import on the CLI or on older releases."""
import inspect
import sys
from .interfaces import check, device_method

# Effective owner A5/Base, ordered arguments, operator calls and required arity.
# Each variant stands on its own. There is no version or file-digest whitelist.
METHODS = {
    '_align_gmm_situ_weight_scale': (('A', 'scale', '', 1),),
    '_execute_kv_quant_sparse_flash_attention_vllm': (('A', 'sfa_impl ql_nope q_pe kv block_table topk_indices actual_seq_lengths_query actual_seq_lengths_key * sparse_mode return_lse', '_execute_kv_quant_sparse_flash_attention_vllm npu_kv_quant_sparse_flash_attention', 8), ('B', 'sfa_impl ql_nope q_pe kv block_table topk_indices actual_seq_lengths_query actual_seq_lengths_key * sparse_mode return_lse packed_query', 'npu_kv_quant_sparse_flash_attention npu_kv_quant_sparse_flash_attention_vllm', 8)),
    '_is_row_cache': (('B', 'var indices updates', '', 3),),
    '_load_cann_quant_lightning_indexer_ops': (('A', '', 'lru_cache', 0),),
    '_restore_mxfp_semantic_dtype': (('A', 'tensors semantic_dtype', 'get_npu_format restore_dtype', 2),),
    '_scatter_cache': (('A', 'var indices updates', 'reshape', 3),),
    'apply_dsa_q_rms': (('A', 'q eps q_norm_without_weight', 'triton_q_rms', 2),),
    'apply_partial_rotary_inplace': (('B', 'x cos sin * start end inverse', '', 3),),
    'build_indexer_local_metadata': (('A', 'query_start_loc seq_lens * num_heads_q head_dim topk global_seq_lens cp_world cp_rank cp_interleave', 'npu_quant_lightning_indexer_v2_metadata', 2),),
    'chunk_scaled_dot_kkt_fwd': (('A', 'num_core bh_step task_num k beta g_cumsum A cu_seqlens chunk_indices T B H Hg K BT BK', '', 16),),
    'clipped_swiglu': (('A', 'hidden_states swiglu_limit swiglu_alpha swiglu_beta', '', 4),),
    'dsa_indexer_scatter_scale_part3': (('A', 'kv_scale indexer_scale_cache slot_mapping', '', 3),),
    'dsa_kv_compress_scatter': (('B', 'cache x slot_mapping', 'npu_scatter_nd_update_sk', 3),),
    'execute_sparse_flash_attention_process': (('B', 'cls sfa_impl ql_nope q_pe kv_cache topk_indices attn_metadata actual_seq_lengths_query actual_seq_lengths_key * block_table sparse_mode return_lse', '_execute_kv_quant_sparse_flash_attention_vllm npu_sparse_flash_attention', 9), ('B', 'cls sfa_impl ql_nope q_pe kv_cache topk_indices attn_metadata actual_seq_lengths_query actual_seq_lengths_key * block_table sparse_mode return_lse packed_query', '_execute_kv_quant_sparse_flash_attention_vllm npu_sparse_flash_attention', 9)),
    'fla_gdn_prefill': (('A', 'q k v g beta initial_state scale prebuilt_meta fused_fwd', '', 9),),
    'fused_gdn_gating': (('A', 'A_log a b dt_bias', 'fused_gdn_gating_patch', 4), ('A', 'A_log a b dt_bias output_raw_beta', 'fused_gdn_gating_patch', 4)),
    'get_dsa_decode_cu_seqlens_cmp_kv': (('A', 'cmp_kv_tensor', '', 1),),
    'get_dsa_decode_cu_seqlens_ori_kv': (('A', 'decode_ratio_to_sas_metadata cache_key seq_lens num_decodes zero_i32 fallback_cu_seqlens', '', 6),),
    'get_dsa_indexer_quant_mode': (('A', '', '', 0),),
    'get_dsa_kernel_block_sizes': (('A', '', '', 0),),
    'get_dsv41_packed_cache_ops': (('A', '', '', 0),),
    'get_indexer_metadata_config': (('A', 'cache_spec hf_config', '', 2),),
    'get_indexer_metadata_op': (('A', '', '_load_cann_quant_lightning_indexer_ops', 0),),
    'get_quant_gmm2_kwargs': (('A', ' * input_dtype act_quant_type weight_quant_type scale_type per_token_scale_type use_bf16 use_mxfp_quant', 'get_quant_gmm2_kwargs', 0),),
    'host_register_flags': (('A', '', '', 0), ('B', '', '', 0)),
    'index_fill': (('A', 'tensor dim indices value', 'reshape scatter_', 4), ('B', 'tensor dim indices value', '', 4)),
    'indexer_quant_scatter': (('A', 'q kv indexer_k_cache indexer_scale_cache indexer_full_cache slot_mapping', 'indexer_compress_epilog_v2 npu_dynamic_quant', 6),),
    'indexer_quant_scatter_part1': (('A', 'kv indexer_k_cache indexer_full_cache slot_mapping', 'indexer_compress_epilog_v2', 4),),
    'indexer_quantize_query': (('A', 'q', 'npu_dynamic_quant', 1),),
    'indexer_select_dcp_candidates': (('A', 'q_li weights kv_cache kv_scale_cache block_table query_start_loc seq_lens quant_scale_query * global_seq_lens cp_world cp_rank cp_interleave qli_metadata topk initialize_outputs', 'npu_quant_lightning_indexer_v2 reshape', 8),),
    'indexer_select_local_candidates': (('A', 'q_li weights kv_cache kv_scale_cache block_table query_start_loc seq_lens quant_scale_query local_visible_lengths * qli_metadata topk', 'npu_quant_lightning_indexer_local_candidates reshape', 9),),
    'indexer_select_post_process': (('A', 'q_li q_li_scale q_li_shape_ori weights kv_cache indexer_k_cache_idx indexer_scale_cache_idx attn_metadata actual_seq_lengths_query actual_seq_lengths_key enable_sparse_li_c8 enable_sparse_li_c4 use_torch_npu_lightning_indexer', '_load_cann_quant_lightning_indexer_ops npu_lightning_indexer npu_quant_lightning_indexer quant_li_metadata_op quant_li_op', 13), ('A', 'q_li q_li_scale q_li_shape_ori weights kv_cache indexer_k_cache_idx indexer_scale_cache_idx attn_metadata actual_seq_lengths_query actual_seq_lengths_key enable_sparse_li_c8 enable_sparse_li_c4 use_torch_npu_lightning_indexer * topk', '_load_cann_quant_lightning_indexer_ops get_qli_metadata npu_lightning_indexer quant_li_op', 13)),
    'kv_cache_load': (('A', 'cache_kv_c cache_k_pe block_table context_seq_len_npu seq_offset key value', 'npu_gather_pa_kv_cache', 7), ('A', 'cache_kv_c cache_k_pe block_table context_seq_len_npu seq_offset key value', 'npu_gather_pa_kv_cache try_load_strided_mla_cache', 7)),
    'maybe_normalize_mxfp_scale_layout': (('A', 'scale', 'reshape', 1),),
    'moe_gating_top_k': (('A', 'x * k k_group group_count group_select_mode renorm norm_type out_flag routed_scaling_factor eps bias_opt', 'npu_moe_gating_top_k', 1),),
    'npu_dynamic_quant': (('A', 'hidden_states dynamic_scale * act_quant_type use_mxfp_quant', 'get_dynamic_mx_quant_scale_alg maybe_normalize_mxfp_scale_layout npu_dynamic_mx_quant npu_dynamic_quant', 1),),
    'npu_fused_infer_attention_score': (('A', 'cls query key value attn_metadata * key_cache value_cache current_key current_value num_heads num_key_value_heads head_size scale is_prefill_no_cache **kwargs', 'npu_fused_infer_attention_score', 5),),
    'npu_gemma_rms_norm': (('A', 'x weight variance_epsilon', 'npu_rms_norm', 3),),
    'npu_grouped_matmul_gmm2': (('A', 'cls * hidden_states weight weight_scale per_token_scale group_list group_list_type input_dtype act_quant_type weight_quant_type scale_type per_token_scale_type use_bf16 use_mxfp_quant bias fallback_output_dtype mxfp_quant_dtype', 'npu_grouped_matmul_gmm2', 1),),
    'npu_grouped_matmul_situ_quant': (('A', ' * x weight group_list group_list_type weight_scale x_scale beta linear_beta mxfp_quant_dtype', '_align_gmm_situ_weight_scale _restore_mxfp_semantic_dtype', 0),),
    'npu_grouped_matmul_swiglu_quant': (('A', ' * x weight group_list weight_scale x_scale bias use_mxfp_quant act_quant_type weight_quant_type swiglu_limit mxfp_quant_dtype', 'npu_grouped_matmul_swiglu_quant_v2', 0),),
    'npu_mm_reduce_scatter_base': (('A', 'x1 x2 hcom world_size * reduce_op bias x1_scale x2_scale comm_turn output_dtype comm_mode', 'npu_mm_reduce_scatter_base', 4),),
    'npu_moe_init_routing': (('A', 'hidden_states topk_ids * scale active_num expert_num expert_tokens_num_type expert_tokens_num_flag active_expert_range quant_mode act_quant_type', 'npu_moe_init_routing_v2', 2),),
    'npu_moe_token_unpermute': (('A', 'permuted_tokens sorted_indices probs', 'npu_moe_token_unpermute', 3),),
    'pad_dsa_decode_slot_mapping': (('A', 'slot_mapping num_decode_tokens compress_ratio num_decodes', '', 4),),
    'prepare_dsa_indexer_key_scale': (('A', 'indexer_scale_cache', '', 1),),
    'prepare_dsa_indexer_query_scale': (('A', 'q_scale', '', 1),),
    'prepare_dsa_indexer_weights': (('A', 'weights', '', 1),),
    'reshape_and_cache': (('A', 'cls key value key_cache value_cache slot_mapping use_bnsd', 'reshape_and_cache', 6),),
    'rms_norm_cast': (('B', 'x weight epsilon', '', 3),),
    'scatter_cache': (('B', 'cls var indices updates', '_is_row_cache _scatter_cache npu_scatter_nd_update_', 4),),
    'solve_tril_16x16': (('A', 'A Ad cu_seqlens chunk_indices T H BT LARGE_BLOCK_T NT B', '', 10),),
    'split_qkv_rmsnorm_rope': (('A', 'input q_weight k_weight q_hidden_size kv_hidden_size head_dim eps q_bias k_bias cos_sin_cache positions', 'qkv_rmsnorm_rope_simt', 11),),
    'split_qkv_rmsnorm_rope_vnorm': (('B', 'input q_weight k_weight q_hidden_size kv_hidden_size head_dim eps q_bias k_bias cos_sin_cache positions', 'qkv_rmsnorm_rope_vnorm', 11),),
    'unpack_dsa_forward_kv_cache': (('A', 'kv_cache compress_ratio', '', 2), ('A', 'kv_cache compress_ratio', 'combine_cache_components', 2)),
    'unpack_dsa_indexer_kv_cache': (('A', 'kv_cache', '', 1), ('A', 'kv_cache', 'combine_cache_components', 1)),
    'warmup_indexer_quant_scatter': (('A', 'hidden_states slot_mapping', 'indexer_compress_epilog_v2', 2),),
}


def active():
    hp = sys.modules.get('vllm_ascend.device.hardware_profile')
    profile=getattr(hp,'get_current_hardware_profile',None)
    return bool(profile and profile().device_adaptor_family.name == 'FP8_OPTIMIZED')


def review(module, names=None):
    from vllm_ascend.device import hardware as hw, hardware_profile as hp
    profile = hp.get_current_hardware_profile()
    soc = hw.AscendDeviceType.A5
    operator = module.DeviceOperator
    check(soc.value == 3 and hw.device_type_from_soc_version('Ascend950') is soc
          and hw.device_type_from_runtime_soc(260) is soc
          and profile == hp.get_hardware_profile(soc) and active()
          and operator is module.A5DeviceAdaptor is module.get_device_adaptor()
          and operator.__mro__[1] is module.BaseDeviceAdaptor, 'A5_DEVICE_DISPATCH')
    types = operator.__mro__[:2]
    if names is None:
        names = sorted({k for t in types for k,v in vars(t).items()
                        if isinstance(v,(classmethod,staticmethod))})
    result = {}
    for key in names:
        owner = next((t for t in types if key in vars(t)), None)
        check(key in METHODS and owner is not None, 'A5_UNREVIEWED:'+key)
        raw = vars(owner)[key]
        check(isinstance(raw,(staticmethod,classmethod)), 'A5_DESCRIPTOR')
        effective = getattr(operator,key)
        fn = inspect.unwrap(raw.__func__)
        check(getattr(effective,'__func__',effective) is raw.__func__
              and fn.__module__ == module.__name__
              and fn.__qualname__ == owner.__name__+'.'+key
              and inspect.getmodule(fn) is module, 'A5_CALLABLE')
        check(device_method(fn,owner.__name__[0],METHODS[key]) == key, 'A5_SOURCE')
        result[key] = owner.__name__
    return result


def require_edges(*names):
    from vllm_ascend.device import device_op
    return review(device_op,names)


def exposed(obj, *, routing=False):
    """Classify a selected branch only, never disable a model due to a sibling."""
    name = getattr(obj,'__name__',type(obj).__name__).replace('_','').lower()
    # Only the reviewed MC2 top-k input is visible, never its inverse permutation.
    if routing and type(obj).__name__ == 'FusedMC2CommImpl':
        return obj
    check(not any(k in name for k in ('fusedmc2','megamoe','splitqkvrmsnormrope',
              'addrmsnormdynamicmxquant','fusedgdngating','flagdnprefill')),
          'FUSED_SOURCE_UNEXPOSED')
    return obj
