"""One semantic registry. Model documents choose edges, never Python symbols."""
from dataclasses import dataclass
from ..service_catalogue import ROLES
from ..service_projection_plan import check


@dataclass(frozen=True, slots=True)
class BranchAdapter:
    role: str
    scope: str
    reader: str
    leaf: str
    family: str
    branches: str

    @property
    def names(self):
        return tuple(self.branches.split())


FLOAT_FORMATS = {'W8A8_MXFP8':'a5_mxfp8','W8A8FP8_DYNAMIC':'a5_fp8',
                 'W4A4_MXFP4':'a5_mxfp4','fp8_native':'a5_block_fp8'}

REGISTRY = (
    BranchAdapter('attention_key_mass','decoder','o_proj.forward',
                  'self_attn','decoder','direct_attention_denominator a5_device_mass'),
    BranchAdapter('norm','decoder','qkv_proj.forward',
                  'input_layernorm','decoder','weighted_rms_norm'),
    BranchAdapter('norm','decoder','gate_up_proj.forward',
                  'post_attention_layernorm','decoder','weighted_rms_norm'),
    BranchAdapter('rotary','decoder','attn.forward',
                  'rotary_emb','rotary','standard_rope'),
    BranchAdapter('mlp_output','decoder','next_norm.add',
                  'mlp','decoder','fused_residual_norm'),
    BranchAdapter('residual_destination','decoder','post_attention_layernorm.add',
                  'post_attention_layernorm','decoder','fused_residual_norm'),
    BranchAdapter('residual_destination','runner','pcp.restore_hidden_states','pcp_manager','','pcp_restore'),
    BranchAdapter('head_reduction','decoder','router._compute_routing','mlp','decoder','router_reduction'),
    BranchAdapter('alias', 'decoder', 'causal_conv1d_update',
                  'linear_attn', 'linear', 'linear_state a5_gdn'),
    BranchAdapter('alias', 'decoder', 'npu_sparse_flash_mla',
                  'self_attn', 'decoder', 'joint_state'),
    BranchAdapter('attention_key_mass', 'decoder', 'mla.inverse_rotary.project',
                  'self_attn', 'decoder', 'mla_denominator a5_packed_mass'),
    BranchAdapter('attention_key_mass', 'decoder', 'qsa.gate.o_proj',
                  'self_attn', 'attention', 'qsa_denominator'),
    BranchAdapter('attention_key_mass', 'decoder', 'sigmoid_gate.o_proj',
                  'self_attn', 'decoder', 'standard_attention_denominator a5_device_mass'),
    BranchAdapter('expert_capacity', 'decoder', 'npu_moe_token_unpermute',
                  'routed_experts', 'decoder', 'all_gather all_to_all_v mc2'),
    BranchAdapter('expert_routing', 'decoder', 'npu_moe_token_unpermute',
                  'routed_experts', 'decoder', 'all_gather all_to_all_v mc2 fused_mc2'),
    BranchAdapter('head_reduction', 'model', 'logits_processor._gather_logits',
                  'lm_head', '', 'independent_head'),
    BranchAdapter('image_patches', 'model', 'ln_pre',
                  'conv1_linear', '', 'patch_linear conv2d_patch conv3d_patch'),
    *(BranchAdapter('image_patches','model',reader,'proj','',
                    'patch_linear conv2d_patch conv3d_patch')
      for reader in ('vision.blocks.0.norm1','visual.position_add','ln_pre','norm1',
                     'blocks.0.norm1','position_add')),
    BranchAdapter('main_cache', 'decoder', 'attn.impl.forward',
                  'self_attn', 'decoder', 'standard_paged_kv a5_device_paged a5_fp8_paged'),
    BranchAdapter('main_cache', 'decoder', 'generic_block_sparse_attention',
                  'self_attn', 'attention', 'qsa'),
    BranchAdapter('main_cache', 'decoder', 'npu_sparse_flash_mla',
                  'self_attn', 'decoder', 'mla a5_packed_dsa'),
    BranchAdapter('matmul_inputs', 'decoder', 'linear',
                  'o_proj', 'decoder', 'bf16_gemm'),
    BranchAdapter('matmul_inputs', 'decoder', 'wo_b.all_reduce',
                  'wo_b', 'decoder', 'output_gemm'),
    BranchAdapter('matmul_inputs', 'model', 'logits_processor._gather_logits',
                  'lm_head', '', 'head_gemm'),
    BranchAdapter('mlp_output', 'decoder', 'attn_hyper_connection',
                  'mlp', 'decoder', 'hyper_connection'),
    BranchAdapter('mlp_output', 'decoder', 'npu_hc_post',
                  'mlp', 'decoder', 'hc_post'),
    BranchAdapter('mlp_output', 'decoder', 'residual.add',
                  'post_feedforward_layernorm', 'decoder', 'standard_residual_add a5_add_norm'),
    BranchAdapter('norm', 'decoder', 'attn.forward',
                  'qk_norm', 'decoder', 'shared_qk_norm a5_gemma_rms'),
    BranchAdapter('norm', 'decoder', 'dsa_v41_forward',
                  'input_layernorm', 'decoder', 'weighted_input_norm a5_dsa_rms'),
    BranchAdapter('norm', 'decoder', 'rotary_emb.forward',
                  'q_norm', 'attention', 'weighted_q_norm'),
    BranchAdapter('projection', 'projection', 'linear',
                  'qkv', '', 'bf16_linear qsa_bf16'),
    BranchAdapter('projection', 'projection', 'npu_quant_matmul',
                  'index_query', '', 'index_query expert_codes'),
    BranchAdapter('projection', 'projection', 'npu_quant_matmul',
                  'qkv', '', 'packed_dynamic_linear single_dynamic_linear a5_mxfp8 a5_fp8 a5_mxfp4 a5_block_fp8'),
    BranchAdapter('projection', 'projection', 'npu_quant_matmul',
                  'qkv', '', 'separate_qkv fused_indexer'),
    BranchAdapter('projection_output', 'decoder', 'torch._foreach_add',
                  'down_proj', 'decoder', 'nonfinite_shared'),
    BranchAdapter('projection_output', 'model', 'compute_logits',
                  'lm_head', '', 'softcap'),
    BranchAdapter('projection_output', 'model', 'logits_processor._gather_logits',
                  'lm_head', '', 'nonfinite_head'),
    BranchAdapter('residual_destination', 'decoder', 'mlp_hyper_connection.combine_and_mix',
                  'self_attn', 'attention', 'hyper_connection'),
    BranchAdapter('residual_destination', 'decoder', 'npu_hc_post.residual',
                  'self_attn', 'decoder', 'hc_post'),
    BranchAdapter('residual_destination', 'decoder', 'residual.add',
                  'post_attention_layernorm', 'decoder', 'standard_residual_add a5_add_norm'),
    BranchAdapter('rotary', 'decoder', '_forward_prepared',
                  'rotary_emb', 'attention', 'indexed_rope a5_split_rope'),
    BranchAdapter('rotary', 'decoder', 'attn.forward',
                  'rotary_emb', 'rotary', 'sliding_rope'),
    BranchAdapter('rotary', 'decoder', 'npu_sparse_flash_mla',
                  'self_attn', 'decoder', 'mla_rope'),
    BranchAdapter('sampler', 'runner', 'categorical_sample',
                  'sampler', '', 'categorical kernel_override exponential_noise'),
    BranchAdapter('sampler', 'runner', 'probs.div_.argmax',
                  'sampler', '', 'exponential_noise categorical kernel_override'),
    BranchAdapter('shared_gate', 'decoder', 'SiluAndMul.forward',
                  'act_fn', 'decoder', 'dense_swiglu'),
    BranchAdapter('shared_gate', 'decoder', 'npu_dequant_swiglu_quant',
                  'shared_experts', 'decoder', 'shared_expert_swiglu a5_clipped_swiglu'),
    BranchAdapter('shared_gate', 'decoder', 'npu_swiglu',
                  'shared_expert', 'decoder', 'shared_expert_swiglu a5_clipped_swiglu'),
    BranchAdapter('tp_local_quant_sum', 'decoder', 'hc_post.x',
                  'wo_b', 'decoder', 'hc_tp_sum a5_mxfp8_reduce a5_int8_reduce'),
    BranchAdapter('tp_local_quant_sum', 'decoder', 'mlp_hyper_connection.combine_and_mix.prev_block_output',
                  'o_proj', 'attention', 'hyper_tp_sum a5_mxfp8_reduce a5_int8_reduce'),
    BranchAdapter('tp_local_quant_sum', 'decoder', 'tp_group.all_reduce',
                  'o_proj', 'decoder', 'tp_sum a5_mxfp8_reduce a5_int8_reduce'),
    BranchAdapter('vocabulary', 'model', 'lm_head.apply',
                  'lm_head', '', 'independent_head'),
    BranchAdapter('vocabulary', 'model', 'torch.nn.functional.linear',
                  'lm_head', '', 'independent_head'),
)


def declared(key, rule):
    names=set(rule.get('adapters',()))
    # W17 emitted a placeholder alongside the real dispatcher names. Read
    # those manifests without ever granting an additional execution route.
    if key in ('expert_routing','expert_capacity') and len(names)>1:
        names.discard('a5_dispatch')
    return names


def registered(key, rule):
    matches = [edge for edge in REGISTRY if edge.role == key
               and edge.scope == rule['scope'] and edge.reader == rule['reader']
               and edge.leaf == rule['path'].split('.')[-1]
               and edge.family == rule.get('family', '')
               and declared(key,rule) <= set(edge.names)]
    check(len(matches) == 1, 'ROLE_READER:' + key)
    return matches[0].names


def validate_rules(doc):
    from ..service_model_manifest import _module, _name, _digest
    from ..service_projection_binding import FILES
    plan = doc['projection']
    check(plan.get('metadata_policy','audit_only') == 'audit_only' and
          all(k in FILES and _digest(v) for k,v in plan['metadata'].items()), 'METADATA_SCHEMA')
    cfg = doc['layer_roles']
    rules = cfg['roles']
    check(set(rules) == {r.key for r in ROLES} and cfg['root'] in doc['paths']['roots']
          and set(cfg)-{'branches','pcp'} == {'root','roles','layer_types'}, 'ROLE_SET')
    if 'pcp' in cfg:
        rule=cfg['pcp']
        check(set(rule)=={'scope','path','reader','adapters'} and rule['path']=='pcp_manager'
              and rule['adapters']==['pcp_restore'] and registered('residual_destination',rule),
              'PCP_RESTORE_RULE')
    readers = {}
    for role in ROLES:
        rule = rules[role.key]
        if rule is None:
            continue
        if 'status' in rule:
            check(set(rule) == {'status','reason'} and _name(rule['reason'])
                  and rule['status'] in ('blocked','not_applicable'), 'ROLE_STATUS')
            continue
        fields = {'scope','path','reader','adapters'}
        if rule['scope'] == 'decoder':
            fields.add('family')
        if role.key == 'mlp_output' and rule.get('terminal') == 'hyper_connection_mixer':
            fields.add('terminal')
        choices = rule['adapters']
        check(set(rule) == fields and _module(rule['path']) and type(choices) is list
              and choices and len(set(choices)) == len(choices)
              and declared(role.key,rule) <= set(registered(role.key, rule)), 'ROLE_ADAPTER:' + role.key)
        readers[role.consumer] = rule['reader']
    check(set(doc['readers']) <= {r.consumer for r in ROLES}
          and readers.items() <= doc['readers'].items(), 'ROLE_READERS')
    check(rules['projection']['path'] in doc['paths']['capabilities'], 'PROJECTION_REFERENCE')
