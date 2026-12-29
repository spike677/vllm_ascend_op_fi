"""Model-relative candidate paths. No dispatch decisions, hooks or grants."""
from functools import lru_cache

from .environment import fingerprint
from .service_projection_plan import checked_resource, check


@lru_cache(maxsize=1)
def _rules():
    digest, doc = checked_resource('layer_roles.json')
    check(doc.get('schema') == 'semantic-layers.1', 'LAYER_SCHEMA')
    return digest, doc['models']


def rules():
    from .service_model_manifest import service
    active=service()
    if active is not None:
        return active.release.digest,dict.fromkeys((active.release.family, active.release.profile), active.roles)
    return _rules()


def _module_path(value):
    return type(value) is str and all(part.isidentifier() and not part.startswith('__')
                                      for part in value.split('.'))


def _declaration(model, layer_roles):
    # The caller binds the model identity to its reviewed, boot-local declaration.
    # Never complete a partial declaration from an unrelated installed resource.
    cfg = rules()[1].get(model) if layer_roles is None else layer_roles
    check(isinstance(cfg, dict), 'LAYER_MODEL')
    check(_module_path(cfg.get('root')), 'LAYER_ROOT')
    return cfg


def _manifest(layer_roles):
    return rules()[0] if layer_roles is None else fingerprint(layer_roles)


def paths(model, role, kinds, *, layer_roles=None, selection=None):
    """Expand a semantic role on the effective, ordered decoder axis, excluding drafts."""
    cfg = _declaration(model, layer_roles)
    roles, families = cfg.get('roles'), cfg.get('layer_types')
    check(isinstance(roles, dict) and isinstance(roles.get(role.key), dict), 'LAYER_ROLE')
    rule = roles[role.key]
    check(_module_path(rule.get('path')), 'LAYER_PATH')
    check(isinstance(families, dict) and all(type(v) is str and v for v in families.values()),
          'LAYER_TYPES')
    from .service_reader_bindings import reader_for
    reader = role.reader(model) if selection is None else reader_for(role.consumer,model,selection=selection)
    check(rule.get('reader') == reader and rule.get('family') in (*families.values(), 'decoder'),
          'LAYER_READER')
    check(isinstance(kinds, (tuple, list)) and kinds and
          all(type(k) is str and k in families for k in kinds), 'LAYER_TYPES')
    return tuple(f"{cfg['root']}.{i}.{rule['path']}" for i, kind in enumerate(kinds)
                 if rule['family'] == 'decoder' or families[kind] == rule['family'])


def reference_norm(selection):
    """Expand a read-only reference using the registered normalized-query interface."""
    from .service_catalogue import NORM
    cfg=selection.document['layer_roles']
    producers=paths(selection.profile,NORM,cfg['axis'],layer_roles=cfg,selection=selection)
    return tuple((p,p.rsplit('.',1)[0]+'.rotary_emb') for p in producers)


def reference(model, text_type):
    from .service_projection_plan import installed
    from .service_projection_binding import effective_geometry
    from .bindings.adapters import canonical
    model = canonical(model)
    digest, doc = installed()
    expected = effective_geometry(model, doc['models'][model]['geometry'], text_type)
    return digest, expected


def axis_review(model, text_type, kinds, *, reference_data=None):
    """Compare the observed order to the reviewed (digest, effective geometry) pair."""
    from .service_projection_binding import geometry_delta
    digest, expected = reference(model, text_type) if reference_data is None else reference_data
    changed = geometry_delta(expected, dict(num_hidden_layers=len(kinds), layer_types=list(kinds)))
    return dict(plan=digest, different=changed, status='unverified' if changed else 'matched')


def reviewed(plan, model, text_type, *, reference_data=None):
    observed = axis_review(model, text_type, plan['axis'], reference_data=reference_data)
    check(observed == plan['geometry'] and not observed['different'], 'LAYER_AXIS_UNVERIFIED')


def text_axis(runner, model, *, layer_roles=None):
    """Check the runtime axis against the actual loaded container, once per boot."""
    cfg = runner.vllm_config.model_config.hf_text_config
    n, kinds = cfg.num_hidden_layers, cfg.layer_types
    root = _declaration(model, layer_roles)['root']
    layers = runner.model.get_submodule(root)
    check(type(n) is int and n > 0 and isinstance(kinds, (list, tuple))
          and len(kinds) == len(layers) == n, 'LAYER_COUNT')
    return layers, tuple(kinds)


def display(model, paths, *, layer_roles=None):
    """The compact label cannot stand in for the ordered paths in a grant."""
    first, *rest = paths
    if not rest and layer_roles is None:
        return first
    prefix = _declaration(model, layer_roles)['root'] + '.'
    check(type(first) is str, 'LAYER_PATH')
    suffix = first[len(prefix):].partition('.')[2]
    if layer_roles is not None:
        check(_module_path(suffix), 'LAYER_PATH')
        for path in (first, *rest):
            check(type(path) is str and path.startswith(prefix), 'LAYER_PATH')
            layer, _, current = path[len(prefix):].partition('.')
            check(layer.isdecimal() and current == suffix, 'LAYER_PATH')
    return prefix + '*.' + suffix if rest else first


def pack_points(records, kinds, geometry, *, model='q4', layer_roles=None):
    """Group homogeneous TP sites without erasing their per-path ownership."""
    check(records,'LAYER_EMPTY')
    first=records[0]
    paths=[r['site'] for r in records]
    check(len(set(paths))==len(paths),'LAYER_DUPLICATE')
    if layer_roles is not None:
        check(all(r['role']==first['role'] and r['method']==first['method'] for r in records),
              'LAYER_SCOPE')
    result=dict(first,site=display(model,paths,layer_roles=layer_roles),
                dispatch=dict(first['dispatch'],axis=list(kinds),paths=paths,geometry=geometry,
                              manifest=_manifest(layer_roles),additional=[r['dispatch'] for r in records[1:]]))
    if len(records)>1:
        for key in ('operands','ownership'):
            result[key]=dict(by_site=[r[key] for r in records])
    result['replica']=result['operands']
    return result


def unpack_points(record, role, text_type, *, model='q4', layer_roles=None, reference_data=None):
    plan=record['dispatch']
    reviewed(plan,model,text_type,reference_data=reference_data)
    paths_expected=paths(model,role,plan['axis'],layer_roles=layer_roles)
    check(record['role']==role.key and paths_expected and list(paths_expected)==plan['paths']
          and record['site']==display(model,paths_expected,layer_roles=layer_roles)
          and plan['manifest']==_manifest(layer_roles)
          and record['replica']==record['operands'],'LAYER_SCOPE')
    def field(key):
        return record[key]['by_site'] if len(paths_expected)>1 else [record[key]]
    first={k:v for k,v in plan.items() if k not in ('axis','paths','manifest','geometry','additional')}
    return [dict(site=path,dispatch=branch,ownership=ownership,operands=operands,replica=operands,
                 method=record['method'],role=record['role']) for path,branch,ownership,operands in
            zip(paths_expected,(first,*plan['additional']),field('ownership'),field('operands'),strict=True)]
