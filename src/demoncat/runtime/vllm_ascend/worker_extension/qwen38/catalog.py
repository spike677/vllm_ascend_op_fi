"""Explicit packaged factories; no file or import paths supplied by RPC."""

ROW14_VARIANTS=[f'row14_{fmt}_{gran}_{scale}' for scale in ['post','pre_saturating'] for fmt in ['int8','fp8'] for gran in ['token','head']]
ROW40_VARIANTS=['row40_in_block','row40_cross_block']

def persistent_factories():
    from .parameter_provider import Row21Provider
    from .weight_body_provider import WeightBodyProvider
    from .lm_head_provider import LMHeadProvider
    from .kv_rows_provider import Row14Provider
    from .kv_misdirect_provider import Row40Provider
    values={'row21_param_perturb':Row21Provider,'row2_faulty_requant':WeightBodyProvider,
        'row2_param_perturb':WeightBodyProvider,'row12_lm_head_weight':LMHeadProvider}
    values.update({v:Row14Provider for v in ROW14_VARIANTS})
    values.update({v:Row40Provider for v in ROW40_VARIANTS})
    return {'external.'+name:factory for name,factory in values.items()}

def resolve(name,persistent):
    if name in persistent:return 'persistent',persistent[name],None
    from .site_factories import (act3_evidence,act3_mantissa_evidence,scale10_evidence,requant11_evidence,input32_evidence,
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
