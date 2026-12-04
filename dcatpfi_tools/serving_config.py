"""Explicit profile routing for the installed deployment host; no new variants."""


def persistent_names():
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.catalog import ROW14_VARIANTS,ROW40_VARIANTS
    return frozenset('external.'+n for n in
        ['row21_param_perturb','row2_faulty_requant','row2_param_perturb','row12_lm_head_weight']+ROW14_VARIANTS+ROW40_VARIANTS)


def text_descriptors(names,persistent):
    if type(names) is not list or not names or len(names)!=len(set(names)):
        raise ValueError('SUITE_DISTINCT_TEXT_MECHANISMS_REQUIRED')
    result={name:resolve(name,persistent) for name in names}
    for name,(kind,factory,stage) in result.items():
        if stage=='vision' or name.startswith(('17.','20.operator_input_precision_transform','external.row38_','external.row6_')) or name=='quant.batch_shared_scale':
            raise ValueError('SUITE_SEPARATE_SCHEDULER_PROFILE_REQUIRED:'+name)
        allowed={'3.act_fn_output_mantissa3_round','3.act_fn_output_fp16_round','external.module_input_gain','external.mlp_output_rows',
            'external.quant_result_saturation','10.qmm_pertoken_scale_gain','11.faulty_requant_half',
            '15.alias_detach','18.api_half','external.row19_bf16_reverse_splitk','20.buffer_substitute',
            '22.wrong_row','39.output_proxy','external.row24_exponential_noise','26.fia_destination',
            '28.fia.query_partition_proxy','18.variance_over4','18.variance_under4','31.scale_transfer_break',
            '31.dequant_requant_path','external.row37_rounding_trunc','39.matmul_range','41.tail_column'}
        if name not in allowed and name not in persistent:
            raise ValueError('SUITE_TEXT_MECHANISM_OUTSIDE_CURRENT_PLAN:'+name)
    return result


def config_for(name,descriptor):
    from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig
    from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig
    number,variant=name.split('.',1)
    cls=PersistentFaultConfig if descriptor[0]=='persistent' else ExternalFaultConfig if descriptor[0]=='external' else FaultConfig
    config=cls(number if number in ('external','quant') else int(number),variant)
    if config.mechanism!=name:raise ValueError('SUITE_ACTUAL_CONFIG_MECHANISM_MISMATCH')
    return config


def descriptors_for(names,profile):
    persistent=persistent_names()
    if profile=='text_1024_tokens4':return text_descriptors(names,persistent)
    if type(names) is not list or not names or len(names)!=len(set(names)):
        raise ValueError('SUITE_DISTINCT_MECHANISMS_REQUIRED')
    if profile=='text_1024_tokens16':
        allowed={'external.row38_entry_int8','external.row38_hccl_int8'}
    elif profile=='vision_deterministic_64_tokens4':
        allowed={'external.conv3d_compute_downcast','17.spatial_padding','external.conv3d_output_gain',
            '20.operator_input_precision_transform','32.conv3d_input_e4m3range_fakequant',
            'external.conv3d_internal_recompute','20.operator_input_precision_transform.bits4',
            '20.operator_input_precision_transform.bits2','20.operator_input_precision_transform.to_fp16'}
    elif profile=='text_1024_batch8_tokens4':allowed={'quant.batch_shared_scale'}
    elif profile=='text_8192_tokens4':allowed={'external.row6_rope_clip4096'}
    else:raise ValueError('SUITE_PROFILE_NOT_ADAPTED')
    if not set(names)<=allowed:raise ValueError('SUITE_MECHANISM_PROFILE_MISMATCH')
    return {name:resolve(name,persistent) for name in names}


def resolve(name,persistent):
    # Only choose a config class here. Factories stay on Workers; the host
    # neither imports torch nor installs a site. CPU tests compare this table
    # with the actual packaged catalog, and live capabilities grant admission.
    if name in persistent:return 'persistent',None,None
    external={
        '3.act_fn_output_fp16_round':'model','3.act_fn_output_mantissa3_round':'model',
        '10.qmm_pertoken_scale_gain':'model','11.faulty_requant_half':'model',
        '32.conv3d_input_e4m3range_fakequant':'vision','external.module_input_gain':'model',
        'external.mlp_output_rows':'model','external.quant_result_saturation':'model',
        'external.row37_rounding_trunc':'model','external.row19_bf16_reverse_splitk':'model',
        'external.row24_exponential_noise':'sampler','external.conv3d_compute_downcast':'vision',
        'external.conv3d_internal_recompute':'vision','external.conv3d_output_gain':'vision',
        'external.row38_entry_int8':'model','external.row38_hccl_int8':'model',
        'external.row6_rope_clip4096':'model','28.fia.query_partition_proxy':'model'}
    if name in external:return 'external',None,external[name]
    from fault_injection.product_contract import PRODUCT_CANDIDATES
    from demoncat.runtime.vllm_ascend.worker_extension.product_native import MECHANISMS
    if name in MECHANISMS:return 'native',None,None
    if name in PRODUCT_CANDIDATES:return 'public',None,None
    raise ValueError('SUITE_MECHANISM_NOT_ADAPTED:'+str(name))


def selected_run(configured, requested=None):
    """Keep the complete deployment configuration for resumed/cross-process runs."""
    if type(configured) is not list or not configured or len(set(configured)) != len(configured):
        raise ValueError('SUITE_DISTINCT_CONFIGURED_MECHANISMS_REQUIRED')
    if requested is None:return list(configured)
    if type(requested) is not list or not requested or len(set(requested)) != len(requested):
        raise ValueError('SUITE_DISTINCT_RUN_SELECTION_REQUIRED')
    if not set(requested) <= set(configured):raise ValueError('SUITE_RUN_SELECTION_NOT_CONFIGURED')
    return [name for name in configured if name in requested]
