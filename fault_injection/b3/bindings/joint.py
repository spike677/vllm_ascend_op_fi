"""Declared joint-cache paths and a bounded, non-production layer projection."""
from copy import deepcopy
from ..service_catalogue import ROLES
from ..service_projection_plan import check


def axes(doc):
    # Names refer to existing first readers, not imports from an external file.
    decoder = {
        'norm': 'input_layernorm',
        'shared_gate': 'mlp.shared_experts',
        'mlp_output': 'mlp',
        'projection_output': 'mlp.shared_experts.down_proj',
        'tp_local_quant_sum': 'self_attn.wo_b',
        'matmul_inputs': 'self_attn.wo_b',
        'expert_routing': 'mlp.experts.routed_experts',
        'expert_capacity': 'mlp.experts.routed_experts',
        **dict.fromkeys(('rotary', 'alias', 'main_cache', 'attention_key_mass',
                         'residual_destination'), 'self_attn'),
    }
    other = {'sampler': ('runner', 'sampler'), 'projection': ('projection', 'index_query'),
             'vocabulary': ('model', 'language_model.lm_head'),
             'head_reduction': ('model', 'language_model.lm_head'),
             'image_patches': ('model', 'vision.patch_embed.proj')}
    choices = {'projection': ['index_query','expert_codes'], 'sampler': ['exponential_noise', 'categorical', 'kernel_override'],
               'expert_routing': ['all_gather', 'all_to_all_v', 'mc2', 'a5_dispatch', 'fused_mc2'],
               'expert_capacity': ['all_gather', 'all_to_all_v', 'mc2', 'a5_dispatch']}
    from .registry import registered
    rules = {}
    for role in ROLES:
        k = role.key
        rule = rules[k] = dict(reader=doc['readers'][role.consumer])
        if k in decoder:
            rule.update(path=decoder[k], scope='decoder', family='decoder')
        else:
            rule.update(zip(('scope', 'path'), other[k]))
        rule['adapters'] = list(choices.get(k) or registered(k,rule))
    return dict(root='language_model.model.layers', roles=rules,
                layer_types={'0':'window', '1':'joint', '2':'compressed'})


def reduced(plan):
    return plan.get('scope') == 'reduced_validation'


def project(doc, layers, metadata):
    """Reindex real source/candidate relationships for a language-only dummy fixture."""
    from ..service_model_manifest import _digest
    result = deepcopy(doc)
    source = result['projection']
    geo = source['geometry']
    check(type(layers) is list and 1 < len(layers) < geo['num_hidden_layers']
          and all(type(i) is int and 0 <= i < geo['num_hidden_layers'] for i in layers)
          and layers == sorted(set(layers)) and layers[0] == 0, 'JOINT_LAYERS')
    check(set(metadata) == {'config.json', 'quant_model_description.json'}
          and all(_digest(v) for v in metadata.values()), 'JOINT_METADATA')
    index = {i:j for j,i in enumerate(layers)}
    cut = geo['candidate_source_layer_id']
    check(cut in index and cut+1 in index and not set(layers).intersection(geo['engram_layer_ids']),
          'JOINT_CANDIDATE')
    geo.update(num_hidden_layers=len(layers), compress_ratios=[geo['compress_ratios'][i] for i in layers],
               candidate_source_layer_id=index[cut])
    for k in ('index_source_layer_ids', 'kv_source_layer_ids', 'engram_layer_ids'):
        geo[k] = [index[i] for i in geo[k] if i in index]
    check(geo['kv_source_layer_ids'] and geo['index_source_layer_ids'], 'JOINT_READERS')
    families = []
    for f in source['families']:
        family = {k:f[k] for k in ('role','format','partition','readers','components','experts')}
        family['layers'] = [index[i] for i in f['layers'] if i in index]
        check(family['layers'], 'JOINT_EMPTY_FAMILY')
        families.append(family)
    result['projection'] = dict(model=source['model'], scope='reduced_validation',
                                geometry=geo, families=families, binding_groups=source['binding_groups'],
                                metadata=dict(metadata), metadata_policy='audit_only', original_layer_ids=list(layers))
    result['layer_roles']['roles']['image_patches'] = dict(status='not_applicable', reason='LANGUAGE_ONLY')
    return result
