"""Reviewed execution candidates. Profile names are labels, never selectors."""
from dataclasses import dataclass
from copy import deepcopy

from ..service_profiles import Q4, V41, ProjectionProfile
from ..service_catalogue import ROLES
from .registry import FLOAT_FORMATS


@dataclass(frozen=True, slots=True)
class Layout:
    key: str
    projection: object
    tp_profile: str
    cache: str
    branches: frozenset


LINEAR = ProjectionProfile('linear','manifest','','declared','manifest')
LAYOUTS = (Layout('q4', Q4, 'q4-tp2', 'separate', frozenset(('separate_qkv','fused_indexer','qsa_bf16'))),
           Layout('v41', V41, 'v41-tp2-ep2', 'joint', frozenset(('index_query','expert_codes'))),
           Layout('dense', LINEAR, 'linear', 'independent',
                  frozenset(('bf16_linear','single_dynamic_linear','packed_dynamic_linear',*FLOAT_FORMATS.values()))))


def valid_identity(identity):
    from ..service_model_manifest import _name
    return (type(identity) is list and bool(identity) and all(
            type(row) is dict and set(row)=={'outer','text','architecture','config_class'} and
            all(_name(row[k]) for k in ('outer','text','architecture')) and
            (row['config_class'] is None or _name(row['config_class'])) for row in identity)
            and len({(r['outer'],r['text'],r['architecture']) for r in identity})==len(identity))


def probe(doc):
    """Select physical ABI from reviewed projection readers. Names carry no privilege."""
    branches = doc['layer_roles']['roles']['projection']['adapters']
    matches = [a for a in LAYOUTS if branches and set(branches) <= a.branches]
    if len(matches) != 1 or not valid_identity(doc['identity']):
        raise ValueError('MODEL_MANIFEST_IDENTITY')
    return matches[0]


def floating_qsa(doc):
    return doc['layer_roles']['roles']['projection']['adapters'] == ['qsa_bf16']


def linear_release():
    from .config import settings
    if settings():
        from ..service_model_manifest import service
        active=service()
        if active.release.family=='dense':
            return active.release
    return None


def canonical(label):
    if label in (None,'dense','linear') or any(label == a.key for a in LAYOUTS):
        return label
    from ..service_model_manifest import service
    active = service()
    if active and active.release.profile == label:
        return active.release.family
    return label


def adapter_for(label):
    name = canonical(label)
    return next((a for a in LAYOUTS if a.key == name), None)


def family_for(projection):
    return next(a.key for a in LAYOUTS if a.projection is projection)


def joint(label):
    adapter = adapter_for(label)
    return adapter is not None and adapter.cache == 'joint'


# Each ID is local to a reviewed consumer. No import names from model data.
_HEAD = ('vocabulary', 'head_reduction', 'matmul_inputs', 'projection_output')
_EXTRA = {**{key: ('model', 'language_model.lm_head') for key in _HEAD},
          'image_patches': ('model', 'visual.patch_embed.proj'),
          'sampler': ('runner', 'sampler'), 'projection': ('projection', 'qkv')}
_MOE = ('all_gather', 'all_to_all_v', 'mc2')
_CHOICES = dict(image_patches=('conv3d_patch',), projection=('separate_qkv', 'fused_indexer'),
                expert_capacity=_MOE, expert_routing=(*_MOE,'fused_mc2'),
                sampler=('categorical', 'kernel_override', 'exponential_noise'))


def sampling_key(branch):
    from ..service_catalogue import SAMPLING_BINDINGS
    mode = {'kernel_override': 'repeat_counter', 'categorical': 'repeat_counter',
            'exponential_noise': 'exponential_noise'}[branch]
    key, = (k for k, spec in SAMPLING_BINDINGS.items() if spec.mode == mode)
    return key


def upgrade(doc):
    result = deepcopy(doc)
    layer_roles=result['layer_roles']
    result['projection']['metadata_policy'] = 'audit_only'
    if layer_roles is None and 'index_query' in result['paths']['capabilities']:
        from .joint import axes
        for group in result['projection']['binding_groups']:
            if group['adapter'] == 'experts' and 'W4A8_DYNAMIC' not in group['formats']:
                group['formats'].append('W4A8_DYNAMIC')
        result.update(revision=2, layer_roles=axes(result))
        return result
    if 'indexed_attention' in layer_roles['layer_types']:
        layer_roles['layer_types'].setdefault('full_attention',layer_roles['layer_types']['indexed_attention'])
    rules = layer_roles['roles']
    for role in ROLES:
        k = role.key
        if k in _EXTRA:
            scope, path = _EXTRA[k]
            rules[k] = dict(path=path, reader=result['readers'][role.consumer])
        else:
            scope = 'decoder'
        from .registry import registered
        rules[k].update(scope=scope)
        rules[k]['adapters'] = list(_CHOICES[k] if k in _CHOICES else registered(k, rules[k]))
    result['revision'] = 2
    return result


def validate_roles(doc):
    """Resolve branch authority from code and physical families, never a second model file."""
    from .registry import validate_rules
    from .joint import reduced
    from ..service_projection_plan import check
    layout = probe(doc)
    if layout.cache == 'independent':
        from .declarations import validate
        validate(doc)
        return
    validate_rules(doc)
    plan = doc['projection']
    g = plan['geometry']
    n = g['num_hidden_layers']
    check(type(n) is int and 0 < n and all(type(g[k]) is int and g[k] > 0 for k in
          ('num_attention_heads','num_key_value_heads','hidden_size','head_dim'))
          and g['hidden_size'] % 16 == 0, 'GEOMETRY')
    check(doc['paths']['capabilities'] == {f['role']:f['role'] for f in plan['families']},
          'FAMILY_REFERENCE')
    cfg = doc['layer_roles']
    if layout.cache == 'joint':
        seq = list(map(str, g['compress_ratios']))
        for field in ('index_source_layer_ids','kv_source_layer_ids','engram_layer_ids'):
            ids = g[field]
            check(sorted(set(ids)) == ids and all(0 <= i < n for i in ids), 'SOURCE_ORDER')
        if reduced(plan):
            ids = plan['original_layer_ids']
            check(len(ids) == n and sorted(set(ids)) == ids and ids[0] == 0
                  and seq[0] == '0' and cfg['roles']['image_patches'] ==
                  dict(status='not_applicable', reason='LANGUAGE_ONLY'), 'JOINT_FIXTURE')
    else:
        seq = g['layer_types']
        if 'qsa_bf16' in cfg['roles']['projection']['adapters']:
            check(floating_qsa(doc) and all(b['formats']==['BF16'] for b in plan['binding_groups'])
                  and all(f['format']=='BF16' for f in plan['families']), 'QSA_BF16_FORMAT')
        check(not reduced(plan) and 'qsa' in {b['adapter'] for b in plan['binding_groups']},
              'QSA_LAYOUT')
    check(len(seq) == n and set(seq) <= cfg['layer_types'].keys(), 'LAYER_TYPES')


def points(doc, role):
    cfg = doc['layer_roles']
    rule = cfg['roles'][role.key]
    if not rule or 'status' in rule:
        return ()
    scope = rule['scope']
    if scope == 'decoder':
        geometry = doc['projection']['geometry']
        axis = geometry.get('layer_types')
        if axis is None:
            axis = tuple(map(str,geometry['compress_ratios']))
        families=cfg['layer_types']
        if rule.get('reader')!=doc['readers'][role.consumer] or not set(axis)<=families.keys():
            raise ValueError('MODEL_MANIFEST_LAYER_TYPES')
        return tuple(f"{cfg['root']}.{i}.{rule['path']}" for i,k in enumerate(axis)
                     if rule['family']=='decoder' or families[k]==rule['family'])
    if scope == 'projection':
        if 'weight_target' in doc['projection']:
            from .declarations import projection_paths
            return tuple(path for _,_,path in projection_paths(doc))
        family = rule['path']
        layers = next(f['layers'] for f in doc['projection']['families'] if f['role'] == family)
        suffix = doc['paths']['suffixes'][family]
        return tuple(f"{cfg['root']}.{i}.{suffix}" for i in layers)
    return (rule['path'],)


def check_branch(rule, branch):
    if branch not in rule['adapters']:
        raise ValueError('BRANCH_NOT_DECLARED:' + branch)
    return branch


def projection_branch(rule, profile, target):
    """Choose a reader from the registered projection family and real partitions."""
    if profile.role == 'index_query':
        branch = 'index_query'
    elif profile.role == 'qkv':
        branch = 'fused_indexer' if len(target.output_partition_sizes) == 4 else 'separate_qkv'
    else:
        raise ValueError('PROJECTION_READER_UNAVAILABLE')
    return check_branch(rule, branch)


def inventory(doc, runner):
    """Resolve the full role map without installing any wrapper."""
    result = {}
    for role in ROLES:
        rule = doc['layer_roles']['roles'][role.key]
        if role.key=='residual_destination' and getattr(getattr(getattr(runner,'vllm_config',None),
                'parallel_config',None),'prefill_context_parallel_size',1)>1:
            from .topology import restore_rule
            rule = restore_rule(doc)
        if not rule or 'status' in rule:
            result[role.key]=dict(rule or dict(status='not_applicable',reason='ROLE_ABSENT'),paths=(),adapters=())
            continue
        paths = (rule['path'],) if rule['scope']=='runner' else points(doc, role)
        if not paths:
            result[role.key]=dict(status='not_applicable',reason='NO_LAYER',paths=(),adapters=())
            continue
        owner = runner if rule['scope'] == 'runner' else runner.model
        for path in paths:
            obj = owner
            for part in path.split('.'):
                obj = getattr(obj, part)
            if obj is None:
                raise ValueError('MISSING_ROLE:' + role.key)
        result[role.key] = dict(scope=rule['scope'], paths=paths, adapters=rule['adapters'])
    return result
