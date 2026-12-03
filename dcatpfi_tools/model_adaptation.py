"""Development-only semantic target selection. No hooks, permits or writes.

An inventory contains observed roles, not names invented from a layer count.
Selecting a path is not evidence of a real consumer or product qualification.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Inventory:
    model_family:str
    roles:dict
    sources:dict

QUANT_ALL=frozenset(('external.module_input_gain','external.quant_result_saturation',
    'quant.batch_shared_scale','10.qmm_pertoken_scale_gain','11.faulty_requant_half',
    '20.buffer_substitute','39.output_proxy','external.row37_rounding_trunc'))
VISUAL=frozenset(('external.conv3d_compute_downcast','17.spatial_padding','external.conv3d_output_gain',
    '20.operator_input_precision_transform','32.conv3d_input_e4m3range_fakequant',
    'external.conv3d_internal_recompute','20.operator_input_precision_transform.bits4',
    '20.operator_input_precision_transform.bits2','20.operator_input_precision_transform.to_fp16'))

def role_for(name):
    if name in QUANT_ALL:return 'quantized_projection'
    if name in VISUAL:return 'vision_patch_conv3d'
    if name.startswith('18.'):return 'rmsnorm_result'
    if name.startswith(('external.row14_','external.row40_')) or name in ('15.alias_detach','28.fia.query_partition_proxy','41.tail_column'):return 'full_attention_cache'
    if name in ('external.row6_rope_clip4096','22.wrong_row'):return 'full_attention_parent'
    if name=='26.fia_destination':return 'full_attention_decoder'
    if name in ('external.row2_faulty_requant','external.row2_param_perturb'):return 'persistent_int8_weight'
    if name=='external.row21_param_perturb':return 'persistent_weight_scale'
    if name=='external.row12_lm_head_weight':return 'vocabulary_weight'
    if name=='external.row19_bf16_reverse_splitk':return 'vocabulary_projection'
    if name=='3.act_fn_output_mantissa3_round':return 'swiglu_result'
    if name=='external.mlp_output_rows':return 'mlp_result'
    if name.startswith('31.'):return 'selected_quantized_projection'
    if name=='39.matmul_range':return 'column_parallel_projection'
    if name=='external.row24_exponential_noise':return 'sampler_exponential_noise'
    if name in ('external.row38_entry_int8','external.row38_hccl_int8'):return 'tp_all_reduce'
    raise ValueError('SEMANTIC_ROLE_UNDECLARED:'+name)

def select(inventory,name):
    if inventory.model_family not in ('qwen38','deepseek_v2'):
        return dict(mechanism=name,role=role_for(name),status='NEEDS_ADAPTATION',targets=[],
                    reason='MODEL_FAMILY_NOT_ADAPTED',qualification_granted=False)
    if inventory.model_family=='deepseek_v2':
        # MLA and Qwen full-attention roles are not interchangeable. Existing
        # V2 product routing supports these three members of the 49-item suite.
        role={'18.api_half':'rmsnorm_result','22.wrong_row':'mla_rotary_input',
              '39.output_proxy':'projection_result'}.get(name)
        if role is None:
            return dict(mechanism=name,role=role_for(name),status='NEEDS_ADAPTATION',targets=[],
                        reason='MODEL_PRODUCT_ROUTE_NOT_ADAPTED',qualification_granted=False)
    else:
        role=role_for(name)
    values=inventory.roles.get(role,())
    if not values:return dict(mechanism=name,role=role,status='NEEDS_ADAPTATION',targets=[],reason='SEMANTIC_ROLE_NOT_OBSERVED',qualification_granted=False)
    targets=sorted(set(values))
    if inventory.model_family=='qwen38' and name=='17.spatial_padding':
        # Preserve the v1 vision-submodel reporting namespace exactly.
        targets=[p.removeprefix('visual.') for p in targets]
    return dict(mechanism=name,role=role,status='TARGET_CANDIDATE',targets=targets,qualification_granted=False)

def qwen38_inventory(module_paths,*,quantized,column_parallel,full_attention,
                     rmsnorm,fused_qk_norm,persistent_weight,persistent_scale,
                     vocabulary_weights,sampler_noise_observed,tp_collective_observed,sources):
    """Consume actual typed census lists. Fixed variants retain their v1 target."""
    paths=set(module_paths)
    def present(values):return sorted(p for p in values if p in paths)
    full=present(full_attention)
    roles=dict(quantized_projection=present(quantized),column_parallel_projection=present(column_parallel),
        full_attention_cache=full,full_attention_parent=present(p.removesuffix('.attn') for p in full),
        full_attention_decoder=present(p.removesuffix('.self_attn.attn') for p in full),
        rmsnorm_result=sorted(set(present(rmsnorm))|set(fused_qk_norm)),
        swiglu_result=sorted(p for p in paths if p.endswith('.mlp.act_fn')),
        mlp_result=sorted(p for p in paths if p.endswith('.mlp')),
        vision_patch_conv3d=present(['visual.patch_embed.proj']),
        vocabulary_projection=present(['language_model.lm_head']),
        vocabulary_weight=sorted(vocabulary_weights),
        persistent_int8_weight=sorted(p for p in persistent_weight if p=='language_model.model.layers.0.linear_attn.in_proj_ba.weight'),
        persistent_weight_scale=sorted(p for p in persistent_scale if p=='language_model.model.layers.0.linear_attn.in_proj_ba.weight_scale'),
        selected_quantized_projection=present(['language_model.model.layers.31.mlp.gate_up_proj']),
        sampler_exponential_noise=['sampler.random_sample.exponential_noise'] if sampler_noise_observed else [],
        tp_all_reduce=['tensor_model_parallel_all_reduce'] if tp_collective_observed else [])
    # Fused labels require an observed parent; never convert a missing module
    # into a synthetic execution site solely because a config says it exists.
    roles['rmsnorm_result']=[p for p in roles['rmsnorm_result'] if '.fused.' not in p or p.split('.fused.')[0] in paths]
    return Inventory('qwen38',roles,sources)


def deepseek_v2_inventory(module_paths,*,rmsnorm,mla_attention,projections,sources,
                         moe_parents=(),gates=(),routed_experts=(),shared_mlps=(),dense_mlps=()):
    """Observed candidates only; callers must separately verify source identity.

    No layer-count expansion, Qwen path fallback, or implied MoE/KV qualification.
    Projection candidates need not equal the later runtime executed-site census.
    """
    paths=set(module_paths)
    def present(values):return sorted(set(values)&paths)
    moe=present(moe_parents)
    shared=present(shared_mlps);dense=present(dense_mlps)
    if set(shared)&set(dense):raise ValueError('V2_SHARED_AND_DENSE_ROLES_OVERLAP')
    def children(values,leaf):
        # These are the reviewed V2 model's explicit child relationships, not
        # guesses from a layer count. Both parent and child must be observed.
        return [p for p in present(values) if p.endswith('.'+leaf) and p.rsplit('.',1)[0] in moe]
    return Inventory('deepseek_v2',dict(rmsnorm_result=present(rmsnorm),
        mla_rotary_input=present(mla_attention),projection_result=present(projections),
        moe_parent=moe,router_projection=children(gates,'gate'),
        routed_expert_runner=children(routed_experts,'experts'),
        shared_mlp_result=children(shared,'shared_experts'),dense_mlp_result=dense),sources)
