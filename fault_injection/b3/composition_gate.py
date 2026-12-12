"""One static gate for offline prediction and live per-fault preparation.

The result authorizes a role trial, never an injection or qualification. Actual
consumer, request ownership and restoration checks remain in each provider.
"""
import re

CONDITIONS=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')

PATTERNS={
 'moe.router.layer0':('moe',('router_gate_to_expert_dispatch',)),
 'qsa.layer3':('qsa',('unfused_qsa_private_page',)),
 'gdn.layer0':('gdn',('prefill_private_slot_to_first_decode',)),
 'tp.collective_buffers':('communication',('actual_tp_all_reduce_buffer',)),
 'decoder.input_and_post_attention_norm':('norm',('plain_norm','add_norm')),
 'decoder.input_and_post_attention_norm.last_four_comparison':('norm',('plain_norm','add_norm')),
 'decoder.logits':('logits',('lm_head_to_sampler',)),
 'decoder.lm_head':('weight',('vocabulary_sharded_weight_reader',)),
 'decoder.dynamic_quant_projection':('quant',('dq_qmm_one_to_one','prepared_input_one_to_one','shared_dq_full_and_prefix')),
 'decoder.local_column_projection':('linear',('local_matrix_reader',)),
 'decoder.native_residual_projection':('native',('residual_to_projection',)),
 'decoder.final_mlp_output_projection.last_valid_token':('linear',('last_request_row_projection',)),
 'decoder.mlp_output':('activation',('mlp_output_consumer',)),
 'decoder.generic_activation':('activation',('module_output_consumer',)),
 'decoder.swiglu_output':('activation',('swiglu_output_consumer',)),
 'attention.output_projection':('weight',('projection_weight_reader',)),
 'attention.full_attention_backend':('attention',('full_attention_writer_reader',)),
 'attention.new_key_all_layers':('paged_kv',('slot_mapping_paged_full_attention',)),
 'attention.rope':('rope',('rotary_qk_reader',)),
 'vision.patch_conv3d':('vision',('patch_convolution',)),
 'sampler.exponential_noise':('sampling',('python_noise_to_sampler',)),
}
ADAPTERS={}
for _adapter,_patterns in PATTERNS.values():
    ADAPTERS.setdefault(_adapter,dict(declared_patterns=[]))['declared_patterns'].extend(
        p for p in _patterns if p not in ADAPTERS[_adapter]['declared_patterns'])


def patterns_for_role(role):
    adapter,patterns=PATTERNS.get(role,('missing',('ROLE_COMPOSITION_ADAPTER_REQUIRED',)))
    return [dict(adapter=adapter,pattern=p) for p in patterns]


def assess(fault,adapters):
    missing=[]
    patterns=fault.get('composition_patterns',[])
    if not patterns:missing.append('COMPOSITION_PATTERN_UNCONFIRMED')
    for pattern in patterns:
        adapter=adapters.get(pattern.get('adapter'))
        if adapter is None or pattern.get('pattern') not in adapter.get('declared_patterns',[]):
            missing.append('UNDECLARED_COMPOSITION:'+str(pattern.get('pattern')))
    for key in CONDITIONS:
        proof=fault.get('conditions',{}).get(key,{})
        refs=proof.get('evidence',[])
        if proof.get('state')!='MATCHED' or not refs or any(
            not isinstance(ref,dict) or not ref.get('path') or not re.fullmatch('[0-9a-f]{64}',ref.get('sha256','')) for ref in refs):
            missing.append(key)
    if fault.get('unresolved_dynamic_branches'):missing.append('UNRESOLVED_DYNAMIC_BRANCH')
    if fault.get('unconfirmed_correspondence'):missing.append('UNCONFIRMED_MODEL_CORRESPONDENCE')
    return dict(public_name=fault.get('public_name'),internal_name=fault.get('internal_name'),
        state='STATIC_CONFIRMABLE_ROLE_TRIAL_REQUIRED' if not missing else 'NOT_OPEN',
        missing=missing,eligible_for_role_trial=not missing,open=False,
        runtime_trial='NOT_RUN',qualification_granted=False)


def assess_all(faults,adapters):
    keys=[(x.get('public_name'),x.get('internal_name')) for x in faults]
    if len(keys)!=len(set(keys)):raise ValueError('DUPLICATE_FAULT_COMPOSITION')
    return [assess(fault,adapters) for fault in faults]


def from_protocols(definition,rule,*,model_evidence,patterns,adapters,sharing_proven,targets_unique,model_wiring=None):
    """Build individual conditions from source-reviewed protocol declarations.

    The caller resolves model wiring/configuration; class-name presence alone
    is not a model evidence record. Each condition keeps its own source refs.
    """
    protocols=rule.get('protocols',[])
    refs=[ref for p in protocols for ref in p.get('source_evidence',[])]
    checks={
        'component_protocol':bool(protocols and refs),
        'producer_consumer':bool(protocols) and all(p.get('producer') and p.get('consumers') for p in protocols),
        'sharing':sharing_proven is True,
        'unique_boundary':targets_unique is True and bool(protocols) and all(p.get('boundary') for p in protocols),
        'lifecycle_recovery':bool(protocols) and all(p.get('binding') and p.get('recovery') for p in protocols),
    }
    evidence=list(model_evidence)+refs
    if model_wiring is not None:
        for key in checks:
            checks[key]=checks[key] and model_wiring.get('conditions',{}).get(key,{}).get('state')=='MATCHED'
    fault=dict(composition_patterns=patterns,
        conditions={k:dict(state='MATCHED' if v and model_evidence else 'UNKNOWN',
            evidence=(list(model_wiring.get('conditions',{}).get(k,{}).get('evidence',[]))+refs) if model_wiring is not None else evidence) for k,v in checks.items()},
        unresolved_dynamic_branches=rule.get('unresolved_dynamic_branches',[]),
        unconfirmed_correspondence=(model_wiring or {}).get('unconfirmed_correspondence',[]))
    result=assess(fault,adapters)
    return dict(result,facts=fault,role=definition['scope'])
