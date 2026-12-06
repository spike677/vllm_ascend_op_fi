"""Declarative extension contracts. These APIs do not install hooks or providers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RoleExtension:
    name:str
    producer_candidates:tuple
    consumer_candidates:tuple
    required_evidence:tuple
    data_kind:str


class ModelPluginRegistry:
    def __init__(self,builtin_roles=()):
        self.roles={};self.reserved=frozenset(builtin_roles)

    def register(self,role):
        if not isinstance(role,RoleExtension) or not role.name or role.name in self.roles or role.name in self.reserved:
            raise ValueError('V11_PLUGIN_ROLE_CONFLICT')
        if (not role.producer_candidates or not role.consumer_candidates or not role.required_evidence
                or role.data_kind not in ('floating_scores','integer_routes','cache_state','cache_key_scale')):
            raise ValueError('V11_PLUGIN_CONTRACT_INCOMPLETE')
        self.roles[role.name]=role

    def review(self,name,evidence):
        role=self.roles[name]
        missing=[key for key in role.required_evidence if evidence.get(key) is not True]
        return dict(role=name,missing=missing,status='CONTRACT_INPUTS_PRESENT' if not missing else 'WAIT_EVIDENCE',
                    candidates_only=True,injection_enabled=False,qualification_granted=False)


V4_ROLES=(
 RoleExtension('v4.router_scores',
  ('AscendMoERunner._compute_router_logits','AscendMoERunner._apply_router_linear','DeepseekV4MoE.forward:F.linear'),
  ('AscendRoutedExperts._select_experts:after_prepare',),
  ('actual_binding_sha','post_prepare_rows','observed_comm_route','float_score_producer','selection_consumer','same_layer_step','tp_ep_members','valid_padding_rows'), 'floating_scores'),
 RoleExtension('v4.mc2_rows',('MoECommMethod.prepare:return','TokenDispatcherWithMC2.token_dispatch','TokenDispatcherWithAll2AllV.token_dispatch'),
  ('TokenDispatcherWithMC2.token_combine','TokenDispatcherWithAll2AllV.token_combine','MoECommMethod.finalize'),
  ('actual_binding_sha','post_prepare_rows','observed_comm_route','separate_combine_boundary','integer_dispatch_routes','combine_input_indices','combine_output_request_join','same_layer_step','tp_ep_members','valid_padding_rows'), 'integer_routes'),
 RoleExtension('v4.compressor_state',('self_attn.compressor',),('self_attn.dsa_attn',),
  ('actual_binding_sha','layer_cache_object_join','writer_reader','page_generation','exact_recovery'), 'cache_state'),
 RoleExtension('v4.indexer_state',('self_attn.indexer.compressor',),('self_attn.indexer',),
  ('actual_binding_sha','layer_cache_object_join','writer_reader','page_generation','exact_recovery'), 'cache_state'),
 RoleExtension('v4.indexer_key_scale',('self_attn.indexer.k_cache:int8_key+fp16_scale',),('self_attn.indexer',),
  ('actual_binding_sha','key_scale_pair_join','writer_reader','valid_padding_rows','page_generation','exact_recovery'), 'cache_key_scale'),
)


def review_router_control(*,owner,expected_owner,members,replies,parameters):
    """CPU contract for real rejection tests; an inactive stop is never one."""
    if parameters!={'variant':'router_quant_noise'}:raise ValueError('V11_ROUTER_INVALID_PARAMETERS')
    if not owner or owner!=expected_owner:raise ValueError('V11_ROUTER_OWNER_MISMATCH')
    if len(members)!=len(set(members)) or not members:raise ValueError('V11_ROUTER_GROUP_INVALID')
    if len(replies)!=len(members) or {r.get('rank') for r in replies}!=set(members):
        raise ValueError('V11_ROUTER_RANK_SET_MISMATCH')
    if any(r.get('owner')!=owner or r.get('written') is not False for r in replies):
        raise ValueError('V11_ROUTER_PREWRITE_STATE_UNPROVEN')
    return dict(prewrite_contract=True,writes=0,injection_enabled=False,qualification_granted=False)
