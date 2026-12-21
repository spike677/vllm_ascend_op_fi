"""Model-relative candidate paths. No dispatch decisions, hooks or grants."""
from functools import lru_cache

from .service_projection_plan import checked_resource, check


@lru_cache(maxsize=1)
def rules():
    digest, doc = checked_resource('layer_roles.json')
    check(doc.get('schema') == 'semantic-layers.1', 'LAYER_SCHEMA')
    return digest, doc['models']


def paths(model, role, kinds):
    """Expand a semantic role on the effective, ordered decoder axis, excluding drafts."""
    digest, models = rules()
    cfg = models[model]
    rule = cfg['roles'][role.key]
    families = cfg['layer_types']
    check(rule['reader'] == role.reader(model) and rule['family'] in {*families.values(), 'decoder'},
          'LAYER_READER')
    check(isinstance(kinds, (tuple, list)) and kinds and
          all(type(k) is str and k in families for k in kinds), 'LAYER_TYPES')
    return tuple(f"{cfg['root']}.{i}.{rule['path']}" for i, kind in enumerate(kinds)
                 if rule['family'] == 'decoder' or families[kind] == rule['family'])


@lru_cache(maxsize=4)
def reference(model, text_type):
    from .service_projection_plan import installed
    from .service_projection_binding import effective_geometry
    digest, doc = installed()
    expected = effective_geometry(model, doc['models'][model]['geometry'], text_type)
    return digest, expected


def axis_review(model, text_type, kinds):
    """Discovery can explain a changed order. A prior release cannot authorize the new routes."""
    from .service_projection_binding import geometry_delta
    digest, expected = reference(model, text_type)
    changed = geometry_delta(expected, dict(num_hidden_layers=len(kinds), layer_types=list(kinds)))
    return dict(plan=digest, different=changed, status='unverified' if changed else 'matched')


def reviewed(plan, model, text_type):
    observed = axis_review(model, text_type, plan['axis'])
    check(observed == plan['geometry'] and not observed['different'], 'LAYER_AXIS_UNVERIFIED')


def text_axis(runner, model):
    """Check the runtime axis against the actual loaded container, once per boot."""
    cfg = runner.vllm_config.model_config.hf_text_config
    n, kinds = cfg.num_hidden_layers, cfg.layer_types
    root = rules()[1][model]['root']
    layers = runner.model.get_submodule(root)
    check(type(n) is int and n > 0 and isinstance(kinds, (list, tuple))
          and len(kinds) == len(layers) == n, 'LAYER_COUNT')
    return layers, tuple(kinds)


def display(model, paths):
    """The compact label cannot stand in for the ordered paths in a grant."""
    first, *rest = paths
    if not rest:
        return first
    root = rules()[1][model]['root']
    return root + '.*.' + first[len(root)+1:].split('.', 1)[1]
