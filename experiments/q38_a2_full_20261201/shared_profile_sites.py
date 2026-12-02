"""Explicit existing factories for the grouped test harness; no new variants."""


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


def serial_descriptors(names,persistent,profile):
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
    else:raise ValueError('SUITE_PROFILE_NOT_ADAPTED')
    if not set(names)<=allowed:raise ValueError('SUITE_MECHANISM_PROFILE_MISMATCH')
    return {name:resolve(name,persistent) for name in names}


def resolve(name,persistent):
    if name in persistent:return 'persistent',persistent[name],None
    from wave_quant import (act3_evidence,act3_mantissa_evidence,scale10_evidence,requant11_evidence,input32_evidence,
        input_evidence,mlp_evidence,saturation_evidence,trunc_evidence,reverse_evidence,
        sampler_evidence,vision_evidence,vision_gain_evidence)
    external={
        '3.act_fn_output_fp16_round':(act3_evidence,'model'),
        '3.act_fn_output_mantissa3_round':(act3_mantissa_evidence,'model'),
        '10.qmm_pertoken_scale_gain':(scale10_evidence,'model'),
        '11.faulty_requant_half':(requant11_evidence,'model'),
        '32.conv3d_input_e4m3range_fakequant':(input32_evidence,'vision'),
        'external.module_input_gain':(input_evidence,'model'),
        'external.mlp_output_rows':(mlp_evidence,'model'),
        'external.quant_result_saturation':(saturation_evidence,'model'),
        'external.row37_rounding_trunc':(trunc_evidence,'model'),
        'external.row19_bf16_reverse_splitk':(reverse_evidence,'model'),
        'external.row24_exponential_noise':(sampler_evidence,'sampler'),
        'external.conv3d_compute_downcast':(vision_evidence,'vision'),
        'external.conv3d_internal_recompute':(vision_evidence,'vision'),
        'external.conv3d_output_gain':(vision_gain_evidence,'vision')}
    if name in external:return 'external',*external[name]
    if name in ('external.row38_entry_int8','external.row38_hccl_int8'):
        from fault_injection.sites.collective38 import Collective38Site
        from fault_injection.sites.collective38_native import NativeCollective38Site
        return 'external',Collective38Site if name.endswith('entry_int8') else NativeCollective38Site,'model'
    if name=='external.row6_rope_clip4096':
        from fault_injection.sites.rope6_clip import Rope6ClipSite
        return 'external',Rope6ClipSite,'model'
    if name=='28.fia.query_partition_proxy':
        from demoncat.runtime.vllm_ascend.worker_extension.approved_external_names import canonical_name
        if canonical_name('external.row28_legal_query32_proxy')!=name:
            raise ValueError('SUITE_QUERY28_CANONICAL_ROUTE_NOT_APPROVED')
        from fault_injection.sites.fia28_query_partition import FIA28QueryPartitionSite
        return 'external',FIA28QueryPartitionSite,'model'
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
