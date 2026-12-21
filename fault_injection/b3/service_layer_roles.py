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


def pack_points(records, kinds, geometry):
    """Group homogeneous TP sites without erasing their per-path ownership."""
    check(records,'LAYER_EMPTY')
    first=records[0]
    paths=[r['site'] for r in records]
    check(len(set(paths))==len(paths),'LAYER_DUPLICATE')
    result=dict(first,site=display('q4',paths),
                dispatch=dict(first['dispatch'],axis=list(kinds),paths=paths,geometry=geometry,
                              manifest=rules()[0],additional=[r['dispatch'] for r in records[1:]]))
    if len(records)>1:
        for key in ('operands','ownership'):
            result[key]=dict(by_site=[r[key] for r in records])
    result['replica']=result['operands']
    return result


def unpack_points(record, role, text_type):
    plan=record['dispatch']
    reviewed(plan,'q4',text_type)
    paths_expected=paths('q4',role,plan['axis'])
    check(paths_expected and list(paths_expected)==plan['paths']
          and record['site']==display('q4',paths_expected) and plan['manifest']==rules()[0]
          and record['replica']==record['operands'],'LAYER_SCOPE')
    def field(key):
        return record[key]['by_site'] if len(paths_expected)>1 else [record[key]]
    first={k:v for k,v in plan.items() if k not in ('axis','paths','manifest','geometry','additional')}
    return [dict(site=path,dispatch=branch,ownership=ownership,operands=operands,replica=operands,
                 method=record['method'],role=record['role']) for path,branch,ownership,operands in
            zip(paths_expected,(first,*plan['additional']),field('ownership'),field('operands'),strict=True)]
