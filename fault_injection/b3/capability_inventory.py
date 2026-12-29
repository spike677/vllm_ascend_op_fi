"""Independent, read-only model facts. No Runtime, resolver, hooks or injection.

Paths identify observations; they are never a semantic selector. Declared config
and actual metadata remain distinguishable. Missing observations are unknown.
"""
import inspect
import types
import copy

from .environment import fingerprint
from .model_profile import stored, tensor_metadata
from .stack import class_name, binding_observation

CONFIG_FIELDS = (
    'hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
    'num_key_value_heads', 'head_dim', 'vocab_size', 'kv_lora_rank', 'q_lora_rank',
    'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim', 'n_routed_experts',
    'num_experts', 'num_experts_per_tok', 'n_shared_experts', 'layer_types',
    'rope_parameters', 'rope_scaling', 'quantization_config', 'mrope_section',
    'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim', 'linear_value_head_dim',
)
GEOMETRY = ('hidden_size', 'intermediate_size', 'input_size', 'output_size',
    'input_size_per_partition', 'output_size_per_partition', 'num_heads',
    'num_kv_heads', 'head_dim', 'kv_lora_rank', 'q_lora_rank', 'qk_rope_head_dim',
    'qk_nope_head_dim', 'v_head_dim', 'num_experts', 'top_k', 'num_key_heads',
    'num_value_heads', 'head_k_dim', 'head_v_dim', 'gather_output',
    'num_k_heads', 'num_v_heads', 'tp_size',
    'org_vocab_start_index', 'org_vocab_end_index', 'num_embeddings_per_partition',
    'padding_size', 'kernel_size', 'stride', 'padding', 'groups')
_MISSING = object()


def plain(value, depth=0):
    """Copy only bounded JSON values, never execute config serialization code."""
    if depth > 6:
        return None
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        import math
        return value if math.isfinite(value) else None
    if type(value) in (tuple, list) and len(value) <= 8192:
        return [plain(x, depth + 1) for x in value]
    if type(value) is dict and len(value) <= 512 and all(type(k) is str for k in value):
        return {k: plain(v, depth + 1) for k, v in value.items()}
    return None


def config_record(config):
    return {k: plain(v) for k in CONFIG_FIELDS
            if (v := stored(config, k, _MISSING)) is not _MISSING}


def module_tree(model, limit=20000):
    """Read torch's stored child registry, including shared edges, without getters."""
    rows, pending, expanded = [], [('', model)], set()
    while pending:
        path, obj = pending.pop()
        if len(rows) >= limit:
            raise ValueError('MODEL_MODULE_TREE_BUDGET_EXCEEDED')
        rows.append((path, obj))
        if id(obj) in expanded:
            continue
        expanded.add(id(obj))
        children = stored(obj, '_modules', {})
        if not isinstance(children, dict):
            raise ValueError('MODEL_CHILD_REGISTRY_UNPROVEN')
        for key, child in reversed(list(children.items())):
            if type(key) is not str or '.' in key:
                raise ValueError('MODEL_CHILD_KEY_INVALID')
            if child is not None:
                pending.append((path + '.' + key if path else key, child))
    return rows


def function_record(obj, name):
    result = binding_observation(obj, name)
    raw = inspect.getattr_static(obj, name, None)
    fun = raw.__func__ if isinstance(raw, types.MethodType) else raw
    try:
        result['signature'] = str(inspect.signature(fun)) if inspect.isfunction(fun) else None
    except (ValueError, TypeError):
        result['signature'] = None
    return result


def module_record(path, module):
    geometry = {k: plain(v) for k in GEOMETRY
                if (v := stored(module, k, _MISSING)) is not _MISSING}
    shard = stored(module, 'shard_indices')
    shard_record = {k: plain(stored(shard, k)) for k in (
        'org_vocab_start_index', 'org_vocab_end_index', 'padded_org_vocab_start_index',
        'padded_org_vocab_end_index', 'added_vocab_start_index', 'added_vocab_end_index',
        'padded_added_vocab_start_index', 'padded_added_vocab_end_index')} if shard is not None else None
    parameters = stored(module, '_parameters', {})
    tensors = {k: tensor_metadata(v) for k, v in parameters.items() if v is not None}
    # torch.strided describes logical indexing, not NPU ND/NZ physical format.
    for v in tensors.values():
        if v is not None:
            v.update(physical_layout=None, physical_layout_reason='PHYSICAL_LAYOUT_NOT_OBSERVED')
    outer = stored(module, 'quant_method')
    inner = stored(outer, 'quant_method') if outer is not None else None
    scheme = inner if inner is not None else outer
    return dict(path=path, type=class_name(module),
        mro=[c.__module__ + '.' + c.__qualname__ for c in type(module).__mro__],
        geometry=geometry, vocabulary_shard=shard_record, parameters=tensors,
        quantization=None if scheme is None else dict(outer=class_name(outer),
            scheme=class_name(scheme), apply=function_record(scheme, 'apply')),
        forward=function_record(module, 'forward'),
        forward_oot=function_record(module, 'forward_oot'),
        active_forward=function_record(module, '_forward_method'))


def fact(value, evidence, reason=None):
    return dict(status='unknown' if value is None else 'known', value=value,
                evidence=evidence, reason=reason if value is None else None)


def valid_group(record):
    if not isinstance(record, dict):
        return False
    members = record.get('members')
    return (isinstance(members, list) and bool(members)
        and all(type(x) is int and x >= 0 for x in members)
        and len(set(members)) == len(members)
        and type(record.get('local_rank')) is int
        and 0 <= record['local_rank'] < len(members)
        and record.get('rank') == members[record['local_rank']]
        and record.get('source') == 'runtime_group')


def collect_topology(worker):
    """Observe each group independently. An absent API is not a singleton group."""
    try:
        from vllm.distributed import parallel_state as ps
    except ImportError:
        return {k: fact(None, [], 'RUNTIME_GROUP_API_UNAVAILABLE')
                for k in ('tp', 'ep', 'pcp', 'dcp', 'pp')}
    result = {}
    for key, api in (('tp', 'get_tp_group'), ('ep', 'get_ep_group'),
                     ('pcp', 'get_pcp_group'), ('dcp', 'get_dcp_group'), ('pp', 'get_pp_group')):
        try:
            getter = getattr(ps, api)
            group = getter()
            members = list(group.ranks)
            import torch.distributed as dist
            if dist.get_world_size(group.cpu_group) != len(members) or dist.get_rank(group.cpu_group) != group.rank_in_group:
                raise ValueError('RUNTIME_GROUP_PROCESS_GROUP_MISMATCH')
            record = dict(members=members, local_rank=group.rank_in_group,
                          rank=worker.rank, source='runtime_group')
            if not valid_group(record):
                raise ValueError('RUNTIME_GROUP_IDENTITY_INCONSISTENT')
            from .stack import StackAdapter
            source = StackAdapter().check_source('tp.parallel_state', inspect.getsourcefile(getter))
            result[key] = fact(record, dict(api=api, process_group_checked=True, source=source))
        except (AttributeError, AssertionError, ValueError, RuntimeError) as error:
            result[key] = fact(None, [api], type(error).__name__ + ':' + str(error))
    return result


def normalized_topology(topology):
    groups = copy.deepcopy(topology) if topology is not None else {k: fact(None, [], 'RUNTIME_GROUP_NOT_OBSERVED')
                             for k in ('tp', 'ep', 'pcp', 'dcp', 'pp')}
    for k in ('tp', 'ep', 'pcp', 'dcp', 'pp'):
        item = groups.get(k)
        if item is None or item.get('status') != 'known' or not valid_group(item.get('value')):
            groups[k] = fact(None, [] if item is None else item.get('evidence', []), 'RUNTIME_GROUP_NOT_PROVEN')
    return groups


def build_inventory(model, *, topology=None, environment=None, runtime_config=None):
    modules = [module_record(p, m) for p, m in module_tree(model)]
    config = stored(model, 'config')
    config_source = 'model.config'
    if config is None:
        config = runtime_config
        config_source = 'runner.vllm_config.model_config.hf_config' if config is not None else 'not_observed'
    text = stored(config, 'text_config', config)
    cfg = config_record(text)
    vis_cfg = stored(config, 'vision_config', _MISSING)
    vision_config = None if vis_cfg is _MISSING or vis_cfg is None else config_record(vis_cfg)
    layers = []
    mla_paths, gdn_paths, moe_paths, vision_paths, qpaths, vocab_paths = [], [], [], [], [], []
    for row in modules:
        g, mro, path = row['geometry'], row['mro'], row['path']
        # Geometry and config corroborate the semantic candidates. These are
        # capabilities, not proof that any forward or consumer has run.
        if all(type(g.get(k)) is int and g[k] > 0 for k in ('kv_lora_rank', 'qk_rope_head_dim')):
            mla_paths.append(path)
        if (all(type(g.get(k)) is int and g[k] > 0 for k in ('num_key_heads', 'num_value_heads', 'head_k_dim')) or
            all(type(g.get(k)) is int and g[k] > 0 for k in ('num_k_heads', 'num_v_heads', 'head_k_dim', 'head_v_dim'))):
            gdn_paths.append(path)
        if type(g.get('num_experts')) is int and g['num_experts'] > 1:
            moe_paths.append(path)
        if any(x in mro for x in ('torch.nn.modules.conv.Conv3d',
                                 'vllm.model_executor.layers.conv.Conv3dLayer')):
            if len(g.get('kernel_size', [])) == 3 and row['forward']['signature']:
                vision_paths.append(path)
        q = row['quantization']
        if q and q['scheme'] in (
            'vllm_ascend.quantization.methods.w8a8_dynamic.AscendW8A8DynamicLinearMethod',
            'vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.AscendW8A8DynamicLinearMethod',
        ):
            w = row['parameters'].get('weight')
            if w and w['dtype'] == 'torch.int8' and q['apply']['admissible']:
                qpaths.append(path)
        shard = row['vocabulary_shard'] or g
        if (type(shard.get('org_vocab_start_index')) is int
                and type(shard.get('org_vocab_end_index')) is int
                and 0 <= shard['org_vocab_start_index'] <= shard['org_vocab_end_index']):
            vocab_paths.append(path)
        if any(k in g for k in ('num_heads', 'num_kv_heads', 'kv_lora_rank', 'head_k_dim')):
            layers.append(dict(path=path, type=row['type'], geometry=g))
    def corroborated(paths, keys, absent_reason):
        positives = [cfg[k] for k in keys if type(cfg.get(k)) is int and cfg[k] > 0]
        if paths and positives:
            return fact(True, dict(modules=paths, config={k: cfg.get(k) for k in keys}))
        if not paths and all(k in cfg and cfg[k] in (0, None, False) for k in keys):
            return fact(False, dict(complete_tree=True, config={k: cfg[k] for k in keys}))
        return fact(None, dict(candidates=paths, config={k: cfg.get(k) for k in keys}), absent_reason)
    features = dict(
        execution_mode=fact('eager' if (environment or {}).get('launch',{}).get('enforce_eager') is True
                            else 'non_eager' if (environment or {}).get('launch',{}).get('enforce_eager') is False else None,
                            ['actual_vllm_model_config.enforce_eager'], '需要 eager'),
        attention_types=fact(layers if layers else None, ['actual_module_geometry'], 'ATTENTION_ROLES_UNPROVEN'),
        mla=corroborated(mla_paths, ['kv_lora_rank'], 'MLA_CONFIGURATION_AND_MODULE_JOIN_UNPROVEN'),
        moe=corroborated(moe_paths, ['n_routed_experts', 'num_experts'], 'MOE_CONFIGURATION_AND_MODULE_JOIN_UNPROVEN'),
        gdn=fact(True if gdn_paths and 'linear_attention' in (cfg.get('layer_types') or []) else None,
                 dict(modules=gdn_paths, layer_types=cfg.get('layer_types')), 'GDN_ROLE_UNPROVEN'),
        vision_tower=fact(True if vision_paths and vision_config is not None else False
                         if vis_cfg is None and not vision_paths else None,
                         dict(modules=vision_paths, vision_config=vision_config), 'VISION_ROLE_UNPROVEN'),
        vision_conv3d=fact(bool(vision_paths), dict(modules=vision_paths, complete_tree=True)),
        w8a8=fact(True if qpaths else None, dict(modules=qpaths,
                    config=cfg.get('quantization_config')), 'ACTUAL_W8A8_SCHEME_UNPROVEN'),
        quantization=fact([dict(path=r['path'], **r['quantization']) for r in modules if r['quantization']],
                         ['actual_scheme_type_apply_and_weight_dtype']),
        storage_layouts=fact(None, dict(parameters=[dict(path=r['path'], parameters=r['parameters'])
                             for r in modules if r['parameters']]), 'PHYSICAL_LAYOUT_NOT_OBSERVED'),
        rope_type=fact(cfg.get('rope_parameters', cfg.get('rope_scaling')),
                       ['model_config'], 'ROPE_CONFIGURATION_UNPROVEN'),
        vocabulary_parallel=fact([dict(path=r['path'], geometry=r['geometry'], shard=r['vocabulary_shard']) for r in modules
                                  if r['path'] in vocab_paths] or None,
                                 ['actual_vocab_geometry'], 'VOCABULARY_SHARD_UNPROVEN'),
        key_widths=fact({k: v for k, v in cfg.items() if k in ('hidden_size', 'intermediate_size',
                     'head_dim', 'kv_lora_rank', 'qk_rope_head_dim', 'v_head_dim', 'vocab_size')},
                       ['model_config', 'actual_module_geometry']),
    )
    groups = normalized_topology(topology)
    result = dict(schema='dcat.model-capabilities.v1', environment=plain(environment or {}),
        config=cfg, config_source=config_source, vision_config=vision_config, modules=modules, features=features,
        topology=groups, complete_module_tree=True, read_only=True,
        actual_forward_observed=False, qualification_granted=False)
    result['sha256'] = fingerprint(result)
    return result


def prerequisite_checks(definition, inventory):
    """The single source of model-precondition decisions is this inventory.

    A positive model fact is necessary, never sufficient, for entry binding.
    Consumers/layout/ownership still require their own shared contracts.
    """
    body = {k: v for k, v in inventory.items() if k != 'sha256'}
    if fingerprint(body) != inventory.get('sha256'):
        raise ValueError('MODEL_CAPABILITY_INVENTORY_SHA_MISMATCH')
    required = []
    kind, scope = definition.get('kind'), definition.get('scope', '')
    if scope == 'vision.patch_conv3d':
        required.append('vision_conv3d')
    if kind in ('quant', 'input', 'native_input'):
        required.append('w8a8')
    if kind == 'weight' and definition.get('handler') != 'vocabulary_zero':
        required.append('w8a8')
    if kind in ('matmul', 'logits') or definition.get('handler') == 'vocabulary_zero':
        required.append('vocabulary_parallel')
    checks = []
    for key in required:
        f = inventory['features'][key]
        status = 'UNKNOWN' if f['status'] != 'known' else 'FAIL' if f['value'] is False or f['value'] == [] else 'PASS'
        checks.append(dict(status=status, feature=key,
            reason=None if status == 'PASS' else 'MODEL_PREREQUISITE_' + ('ABSENT:' if status == 'FAIL' else 'UNKNOWN:') + key,
            evidence=dict(inventory_sha256=inventory['sha256'], fact=f)))
    if kind == 'native_attention':
        hidden = inventory['features']['key_widths']['value'].get('hidden_size')
        status = 'UNKNOWN' if hidden is None else 'PASS' if hidden == 5120 else 'FAIL'
        checks.append(dict(status=status, feature='hidden_size',
            reason=None if status == 'PASS' else 'ROW26_FIXED_RESIDUAL_WIDTH_UNPROVEN_OR_DIFFERENT',
            evidence=dict(inventory_sha256=inventory['sha256'], actual=hidden, required=5120)))
    return checks
