"""Frozen-input candidate grouping; names do not themselves grant qualification.

Cross-process and resumed serial runs configure ALL names in a profile, then
select the required subset. Frozen implementation equality is checked by the
final evidence gate; these commands cannot reuse historical receipts.
"""
PROFILES = {'text_1024_tokens4': ['external.row2_faulty_requant', 'external.row2_param_perturb', '3.act_fn_output_mantissa3_round', 'external.module_input_gain', 'external.mlp_output_rows', 'external.quant_result_saturation', '10.qmm_pertoken_scale_gain', '11.faulty_requant_half', 'external.row12_lm_head_weight', 'external.row14_int8_token_post', 'external.row14_int8_head_post', 'external.row14_fp8_token_post', 'external.row14_fp8_head_post', 'external.row14_int8_token_pre_saturating', 'external.row14_int8_head_pre_saturating', 'external.row14_fp8_token_pre_saturating', 'external.row14_fp8_head_pre_saturating', '15.alias_detach', '18.api_half', 'external.row19_bf16_reverse_splitk', '20.buffer_substitute', 'external.row21_param_perturb', '22.wrong_row', '39.output_proxy', 'external.row24_exponential_noise', '26.fia_destination', '28.fia.query_partition_proxy', '18.variance_over4', '18.variance_under4', '31.scale_transfer_break', '31.dequant_requant_path', 'external.row37_rounding_trunc', '39.matmul_range', 'external.row40_in_block', 'external.row40_cross_block', '41.tail_column'], 'vision_deterministic_64_tokens4': ['external.conv3d_compute_downcast', '17.spatial_padding', 'external.conv3d_output_gain', '20.operator_input_precision_transform', '32.conv3d_input_e4m3range_fakequant', 'external.conv3d_internal_recompute', '20.operator_input_precision_transform.bits4', '20.operator_input_precision_transform.bits2', '20.operator_input_precision_transform.to_fp16'], 'text_1024_tokens16': ['external.row38_entry_int8', 'external.row38_hccl_int8'], 'text_1024_batch8_tokens4': ['quant.batch_shared_scale'], 'text_8192_tokens4': ['external.row6_rope_clip4096']}


# First final runs exercise the previously unproven bridges before the rest.
# The configured set stays complete; cross-process --run-only keeps this order.
for _profile, _first in {
    'text_1024_tokens4': ['external.row14_int8_token_post', 'external.row2_faulty_requant',
        'external.row40_in_block', 'external.row24_exponential_noise', 'external.row12_lm_head_weight'],
    'text_1024_tokens16': ['external.row38_hccl_int8'],
}.items():
    assert set(_first) <= set(PROFILES[_profile])
    PROFILES[_profile] = _first + [name for name in PROFILES[_profile] if name not in _first]


REPRESENTATIVES = {'text_1024_tokens4': ['external.row2_faulty_requant', 'external.row2_param_perturb', 'external.module_input_gain', 'external.mlp_output_rows', 'external.quant_result_saturation', 'external.row14_int8_token_post', '15.alias_detach', 'external.row19_bf16_reverse_splitk', 'external.row24_exponential_noise', 'external.row40_in_block', '41.tail_column'], 'vision_deterministic_64_tokens4': ['external.conv3d_compute_downcast', '17.spatial_padding', '20.operator_input_precision_transform'], 'text_1024_tokens16': ['external.row38_entry_int8'], 'text_1024_batch8_tokens4': [], 'text_8192_tokens4': ['external.row6_rope_clip4096']}


def cross_process_groups(observed, classes, implementation_sha):
    """Plan from each mechanism's observed identity, never infer it from profile."""
    expected={name:profile for profile,names in PROFILES.items() for name in names}
    if len(observed)!=len(expected) or {r.get('mechanism') for r in observed}!=set(expected):
        raise ValueError('CROSS_PLAN_ALL_FINAL_MECHANISMS_REQUIRED')
    groups={}
    for row in observed:
        name=row['mechanism'];identity=row.get('deployment_sha256')
        if row.get('implementation_sha256')!=implementation_sha or not isinstance(identity,str) or len(identity)!=64 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('CROSS_PLAN_FINAL_IDENTITY_REQUIRED')
        if row.get('profile')!=expected[name] or name not in classes:
            raise ValueError('CROSS_PLAN_PROFILE_OR_CLASS_MISMATCH')
        key=(classes[name],identity)
        group=groups.setdefault(key,dict(class_id=key[0],deployment_sha256=identity,profile=expected[name],mechanisms=[]))
        if group['profile']!=expected[name]:raise ValueError('CROSS_PLAN_DIGEST_PROFILE_CONTRADICTION')
        group['mechanisms'].append(name)
    order={name:i for i,name in enumerate(expected)}
    for group in groups.values():
        group['mechanisms'].sort(key=order.__getitem__)
        group['representative']=group['mechanisms'][0]
    return sorted(groups.values(),key=lambda g:order[g['representative']])
