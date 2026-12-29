"""Read-only preflight of the Q4 temporary projection set in one live service.

The input to capture is a pair of existing Worker inventories. Historical
task reports, permits and forward counts are deliberately not inputs.
Neither function installs hooks, issues a permit or proves consumption.
"""
from copy import deepcopy

from .environment import fingerprint
from .service_admission import deployment, location_identity
from .service_expert_binding import Inventory as ExpertInventory
from .service_expert_replica import verify_inputs
from .service_projection_binding import ROOTS, SUFFIX, stamp
from .service_projection_events import require
from .service_projection_plan import installed, branch_axes
from .service_qsa_replicas import Inventory as QsaInventory, verify_sites


# Retain the original role set for previously shipped selection protocols.
BASE_MODES = ('saturation', 'previous', 'requant')
TEMPORARY_MODES = BASE_MODES + ('shared_int8', 'requant_scale', 'transfer', 'floor_fixed', 'previous_scale')



def _edge_axis(axes, unit, unshared):
    """The previous-scale donor is defined only on a shared QKV/index pair."""
    if unit != 'adjacent_scale':
        require(not unshared, 'COMBINED_UNSHARED')
        return axes
    pairs = axes.get('qsa', ())
    layers = {i for _, i in pairs}
    require(all(type(i) is int and i in layers for i in unshared)
            and list(unshared)==sorted(set(unshared))
            and set(pairs)=={(k,i) for i in layers for k in ('qkv','qsa_index')},
            'COMBINED_UNSHARED')
    visible=tuple(k for k in pairs if k[1] not in unshared)
    require(visible,'PREDECESSOR_NO_SEPARATE_SHARED_READER')
    return {'qsa':visible}


def projected_axes(plan, prefix, excluded, fused=(), *, unit=None, unshared=()):
    """Independent logical expectation. A missing Worker report never reduces the scope."""
    axes=branch_axes(plan)
    if not excluded and not fused:
        return _edge_axis(axes,unit,unshared)
    group,=[g for g in plan['binding_groups'] if g.get('exclude')]
    keys=axes[group['adapter']]
    omitted=set()
    for row in (*excluded,*fused):
        layer=row['layer']
        require(type(layer) is int and layer not in omitted and set(row)=={'layer','path','widths'}
                and all((r,layer) in keys for r in group['roles'])
                and row['path']==f"{prefix}.{layer}."+SUFFIX[group['roles'][0]]
                and type(row['widths']) is list and len(row['widths'])==len(group['roles'])
                and all(type(n) is int and n>0 for n in row['widths']),'COMBINED_EXCLUSION')
        omitted.add(layer)
    require(all([r['layer'] for r in pairs]==sorted(r['layer'] for r in pairs)
                for pairs in (excluded,fused)),'COMBINED_EXCLUSION_ORDER')
    omitted={r['layer'] for r in excluded}
    axes[group['adapter']]=tuple(k for k in keys if k[1] not in omitted)
    remaining={k:v for k,v in axes.items() if v}
    require(remaining,'COMBINED_NO_TARGET')
    return _edge_axis(remaining,unit,unshared)


def pinned_axis(inventory,name):
    """Derive exclusions from startup reader eligibility, never from observed hits."""
    spec=temporary_contract(name)
    options=dict(excluded=inventory.omitted_pairs(name),fused=inventory.visible_pairs(name),unit=spec['unit'])
    if spec['unit']=='adjacent_scale':
        options['unshared']=sorted(row['layer'] for _,_,row in inventory.layers if not row['share_eligible'])
    return options


def physical_branches(cache, bindings, *, excluded=(), fused=(), unit=None, unshared=()):
    """Resolve already pinned writers. Sharing a slot retains every logical dependency.

    This is structural only. Each adapter still proves the actual call and
    its local shard before a read may be counted or a change committed.
    """
    from .service_composite import BranchSpec
    model = cache.declaration
    require(not cache.revoked and cache.profile == model['model']
            and cache.binding_groups == model['binding_groups'], 'COMBINED_GENERATION')
    axes = projected_axes(model, cache.prefix, excluded, fused, unit=unit, unshared=unshared)
    require(set(bindings) == set(axes) and all(b is not None for b in bindings.values())
            and len({id(b) for b in bindings.values()}) == len(bindings), 'COMBINED_ADAPTERS')
    readers = {f['role']: f['readers'] for f in model['families']}
    merged = {row['path']: tuple(row['widths']) for row in fused}
    claimed = set()
    specs = []
    for label, keys in axes.items():
        slots, dependencies = {}, []
        for key in keys:
            pin = cache.pins.get(key)
            require(pin is not None and (pin.role, pin.layer) == key and pin.path
                    and (pin.path == cache.logical[key] or pin.path in merged)
                    and pin.split == merged.get(pin.path), 'COMBINED_MISSING_WRITER')
            slots.setdefault(pin.path, set()).add(key)
            role, layer = key
            dependencies.extend((role, layer, reader) for reader in readers[role])
        for path, group in slots.items():
            require(path not in claimed and all(cache.aliases.get(k) == group for k in group)
                    and len({id(cache.pins[k].methods[0]) for k in group}) == 1,
                    'COMBINED_SHARED_OR_FUSED_STORAGE')
            claimed.add(path)
        specs.append(BranchSpec(label, bindings[label], tuple(('dispatch', path) for path in slots),
                                tuple(dict.fromkeys(dependencies))))
    require(merged.keys() <= claimed, 'COMBINED_MISSING_WRITER')
    return tuple(specs)


def joint_mode(plan, mode):
    return any(mode in group.get('joint', {}).get('modes', ()) for group in plan['binding_groups'])


def service_plan(name, owners, sites, *, profile=None):
    """Compile control expectations only from the selected binding and contract."""
    from .service_composite import ServicePlan
    _,plan,spec=_declaration(name,profile)
    require(sites,'COMBINED_PLAN_MEMBERS')
    first=sites[0]
    excluded=first.get('excluded_pairs',[])
    declared=set(branch_axes(plan))
    fused=first.get('fused_pairs',[])
    require(not fused or joint_mode(plan, spec['mode']), 'COMBINED_FUSED_MODE')
    unshared=first.get('unshared',[])
    roles=tuple(projected_axes(plan,first['prefix'],excluded,fused,unit=spec['unit'],unshared=unshared))
    require(len(sites)==len(owners.members) and all(
            s['rank']==rank and s['boot']==boot and s['name']==name and s['prefix']==first['prefix']
            and s.get('unshared',[])==unshared and s.get('excluded_pairs',[])==excluded and s.get('fused_pairs',[])==fused
            and all(s[role]['ticket'] for role in roles) and (set(s)&declared)==set(roles)
            for s,rank,boot in zip(sites, owners.members, owners.boots, strict=True)),
            'COMBINED_PLAN_MEMBERS')
    targets=(fingerprint((s['binding'],tuple(s[k]['ticket'] for k in roles))) for s in sites)
    return ServicePlan.bind(name,spec['version'],spec['recovery'],owners,roles,targets)


def temporary_contract(name):
    """Only reviewed adapters. A local contract is not an all-group permit."""
    from .service_projection_plan import contract_rows
    rows = [r for r in contract_rows() if r['name'] == name]
    require(len(rows) == 1 and rows[0]['mode'] in TEMPORARY_MODES,
            'COMBINED_PRIMITIVE')
    return rows[0]


def _declaration(name,profile=None):
    digest, document = installed()
    spec = temporary_contract(name)
    # installed() already verifies every public/internal mapping and exact gain types.
    rows = [r for r in document['contracts'] if r['name'] == name]
    require(len(rows) == 1 and rows[0] == dict(spec, public=rows[0]['public']), 'COMBINED_PRIMITIVE')
    if profile is None:
        # The installed ordinary producer adapter determines the original
        # deployment for callers using the unversioned two-branch protocol.
        profile,=(k for k,v in document['models'].items() if 'producer_binding' in v)
    plan=document['models'][profile]
    require(plan['model']==profile,'COMBINED_PROFILE')
    return digest,plan,spec


def _sites(plan, prefix, excluded=()):
    """Expand the installed logical set independently of a Worker's reports."""
    from .service_model_manifest import service
    active=service()
    roots,suffix=(active.locations['roots'],active.locations['suffixes']) if active else (ROOTS,SUFFIX)
    require(prefix in roots and (not active or prefix==active.roles['root']), 'COMBINED_ROOT')
    return {key:f'{prefix}.{key[1]}.'+suffix[key[0]]
            for points in projected_axes(plan,prefix,excluded).values() for key in points}


def _proof(row, identity, roles=None):
    if roles is None:
        _,plan,spec=_declaration(row['name'],identity['profile'])
        roles=projected_axes(plan,row['prefix'],row.get('excluded_pairs',()),row.get('fused_pairs',()),
                             unit=spec['unit'],unshared=row.get('unshared',()))
    content=dict(identity=stamp(identity),name=row['name'],prefix=row['prefix'])
    for role in roles:
        content[role]=row[role]['witness']
    for key in ('excluded_pairs','fused_pairs','unshared'):
        if key in row:
            content[key]=row[key]
    return fingerprint(content)


def _same_instance(qsa, expert, digest, plan, *, excluded=(),fused=()):
    require(isinstance(qsa, QsaInventory) and isinstance(expert, ExpertInventory)
            and qsa.cache is expert.cache and qsa.runner is expert.runner and qsa.ops is expert.ops
            and qsa.identity == expert.identity, 'COMBINED_INSTANCE')
    runner, identity, cache = qsa.runner, qsa.identity, qsa.cache
    require(cache.digest == digest and cache.profile == plan['model']
            and qsa.epoch == expert.epoch == cache.epoch == identity['boot']
            and runner.execute_model == qsa.execute and runner.prepare_inputs == qsa.prepare
            and deployment(runner) == identity['runtime'], 'COMBINED_GENERATION')
    paths = _sites(plan, cache.prefix)
    require(cache.logical == paths and set(cache.pins) == set(paths), 'COMBINED_INCOMPLETE')
    if excluded or fused:
        from .service_qsa_prebound import fused_exclusions
        physical=sorted([*excluded,*fused],key=lambda r:r['layer'])
        require(fused_exclusions(cache)==physical,'COMBINED_EXCLUSION_DRIFT')
        paths=_sites(plan,cache.prefix,excluded)
    aliases={(role,row['layer']) for row in fused for role in ('qkv','qsa_index')}
    for key, path in paths.items():
        if key in aliases:
            continue  # both pins were checked as one complete physical pair above
        pin = cache.pins[key]
        require(pin.path == path and pin.split is None and cache.aliases[key] == {key},
                'COMBINED_SHARED_OR_FUSED_STORAGE')
    return paths


def _site(inventory, name):
    target = inventory.targets.get(name)
    require(target is not None and target.inventory is inventory and target.scope.name == name
            and target.scope.ticket == target.facts['ticket'], 'COMBINED_BINDING')
    if isinstance(inventory, QsaInventory):
        inventory.check_entry(target.scope)
    inventory.current(target.scope)
    return deepcopy(target.facts)


def capture(qsa, expert, name):
    """Capture both live bindings before attach, without invoking resolve/permit."""
    digest, plan, _ = _declaration(name,qsa.cache.profile)
    excluded,fused=qsa.omitted_pairs(name),qsa.visible_pairs(name)
    _same_instance(qsa,expert,digest,plan,excluded=excluded,fused=fused)
    identity = qsa.identity
    row = dict(name=name, rank=identity['rank'], boot=identity['boot'], prefix=qsa.cache.prefix)
    if excluded:
        row['excluded_pairs']=deepcopy(excluded)
    if fused:
        row['fused_pairs']=deepcopy(fused)
    sources=dict(qsa=qsa,expert=expert)
    options=pinned_axis(qsa,name)
    if options.get('unshared'):
        row['unshared']=options['unshared']
    roles=projected_axes(plan,row['prefix'],**options)
    for kind in roles:
        row[kind]=_site(sources[kind],name)
    row['binding'] = _proof(row, identity, roles)
    return row


def _selection(plan, digest, paths, info, *, experts):
    keys = sorted(k for k in paths if (k[0] == 'experts') == experts)
    expected = fingerprint(dict(plan=digest, profile=plan['model'], scope=plan['scope'], roles=keys))
    require(info['manifest'] == digest and info['selection'] == expected, 'COMBINED_SELECTION')


def _linear(plan, digest, paths, qsa, fused=()):
    _selection(plan, digest, paths, qsa, experts=False)
    cfg = plan['geometry']
    layers = sorted(i for role, i in paths if role == 'qkv')
    require(qsa['geometry'] == dict(layers=layers, q=cfg['num_attention_heads'],
                kv=cfg['num_key_value_heads'], dim=cfg['head_dim'],
                index=(cfg['indexer_n_heads'] + cfg['indexer_kv_heads']) * cfg['indexer_head_dim'])
            and layers == sorted(i for role, i in paths if role == 'qsa_index'),
            'COMBINED_QSA_GEOMETRY')
    merged={p['layer'] for p in fused}
    for pair in qsa['readers']:
        i=pair['layer']
        if i in merged:
            path=paths['qkv',i]
            require(pair.get('fused') is True and pair['hot'] is True
                    and pair['share_eligible'] is False and pair['qkv']==pair['index']==path,
                    'COMBINED_FUSED_READER')
        else:
            require('fused' not in pair and pair['share_eligible'] is True and type(pair['hot']) is bool
                    and pair['qkv'] == paths['qkv', i] and pair['index'] == paths['qsa_index', i],
                    'COMBINED_QSA_READER')


def _closure(plan, digest, prefix, qsa, expert, spec, excluded=(),fused=(),unshared=()):
    paths = _sites(plan, prefix, excluded)
    if spec['unit']=='adjacent_scale':
        require(qsa and expert is None and not fused and 'adapter' not in qsa
                and qsa['scale_edge']['unshared']==list(unshared),'PREDECESSOR_SITE')
        paths={k:v for k,v in paths.items() if k[0]!='experts' and k[1] not in unshared}
    if qsa is not None:
        require(qsa.get('excluded_pairs',[])==list(excluded),'COMBINED_EXCLUSION_DRIFT')
        require(qsa.get('fused_pairs',[])==list(fused),'COMBINED_FUSED_DRIFT')
        _linear(plan, digest, paths, qsa, fused)
        if spec['unit']=='adjacent_scale':
            require(sorted(r['layer'] for r in qsa['readers'])==qsa['geometry']['layers'],'PREDECESSOR_SITE')
            return dict(qsa=qsa['readers'],w13=[],opaque_w2=[],scale_edge=qsa['scale_edge'])
    require(expert['mode'] == spec['mode'] and expert['unit'] == spec['unit']
            and expert['variant'] == spec['version'], 'COMBINED_VARIANT')
    if qsa is None:
        require(not any(r!='experts' for r,_ in paths),'COMBINED_MISSING_LINEAR')
    elif spec['unit'] == 'producer':
        require(qsa.get('adapter') == plan['producer_binding']['adapter'], 'COMBINED_PRODUCER')
    else:
        # Both consumer operations require the unmodified producer packet.
        # A borrowed code row is returned in place. A private multiplier
        # must leave both the code and the original scale unchanged.
        require(spec['unit'] in ('borrowed_input', 'consumer_scale') and 'adapter' not in qsa
                and expert['opaque_activation_layers']==[], 'COMBINED_CONSUMER_INPUT')
    _selection(plan, digest, paths, expert, experts=True)
    cfg = plan['geometry']
    routed = sorted(i for role, i in paths if role == 'experts')
    require(expert['layers'] == routed and expert['paths'] == [paths['experts', i] for i in routed]
            and expert['hidden'] == cfg['hidden_size'] and expert['experts'] == cfg['num_experts']
            and expert['k'] == cfg['num_experts_per_tok'], 'COMBINED_EXPERT_READER')
    return dict(qsa=qsa['readers'] if qsa else [], w13=expert['paths'],
                opaque_w2=[paths['experts', i] for i in expert['opaque_activation_layers']])


def preflight(rows, owners, identities, name):
    """Check the ordered Worker census. No historical or single-site fallback."""
    owners.verify_identities(identities)
    digest, plan, spec = _declaration(name,identities[0]['profile'])
    require(rows and len(rows) == len(owners.members), 'COMBINED_MEMBERS')
    prefix = rows[0]['prefix']
    excluded=rows[0].get('excluded_pairs',[])
    fused=rows[0].get('fused_pairs',[])
    require(not fused or joint_mode(plan, spec['mode']), 'COMBINED_FUSED_MODE')
    unshared=rows[0].get('unshared',[])
    axes=projected_axes(plan,prefix,excluded,fused,unit=spec['unit'],unshared=unshared)
    declared=set(branch_axes(plan))
    qsa, expert = [], []
    if excluded or fused:
        # Only an entire fourth-slice alias group can be skipped. Check its
        # column geometry independently of the local adapter's two widths.
        cfg=plan['geometry']
        q,kv,d=cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['head_dim']
        index=(cfg['indexer_n_heads']+cfg['indexer_kv_heads'])*cfg['indexer_head_dim']
        for group in owners.tp:
            n=len(group)
            require(n and q%n==0 and (kv%n==0 or n%kv==0),'COMBINED_EXCLUSION_SHARD')
            main=2*d*(q//n+max(1,kv//n))
            require(all(r['widths']==[main,index] for r in (*excluded,*fused)),'COMBINED_EXCLUSION_WIDTHS')
    for row, identity in zip(rows, identities, strict=True):
        require(row.get('unshared',[])==unshared and row.get('excluded_pairs',[])==excluded and row.get('fused_pairs',[])==fused and
                (set(row)&declared)==set(axes) and 'binding' in row and
                row['rank'] == identity['rank'] and row['boot'] == identity['boot']
                and row['name'] == name and row['prefix'] == prefix
                and row['binding'] == _proof(row, identity, axes), 'COMBINED_BINDING')
        if 'qsa' in axes:
            a=row['qsa']
            require(a['role']==plan['producer_binding']['role'] and
                    a['site']==prefix+'.'+plan['producer_binding']['model']['module_glob'],
                    'COMBINED_LINEAR_WITNESS')
            qsa.append(a)
        if 'expert' not in axes:
            continue
        b=row['expert']
        require(b['role']==plan['producer_binding']['role']
                and b['dispatch'].get('column_return') == ('dp_tp.1' if len(identity['tp']) > 1 else None)
                and b['witness'] == location_identity(identity, b['site'], b['method'], b['ownership'],
                    dict(ticket=b['ticket'], dispatch=b['dispatch'])), 'COMBINED_EXPERT_WITNESS')
        expert.append(b)
    if qsa:
        verify_sites(qsa,owners,identities,name)
    placement = verify_inputs(expert, owners, name, layered=True) if expert else None
    scope=_closure(plan,digest,prefix,qsa[0]['dispatch'] if qsa else None,
                   expert[0]['dispatch'] if expert else None,spec,excluded,fused,unshared)
    missing=[]
    if unshared:
        missing.append(dict(role='qsa',reason='SHARED_SCALE_EDGE_ABSENT',layers=unshared))
    if excluded:
        group,=[g for g in plan['binding_groups'] if g.get('exclude')]
        missing.append(dict(role=group['adapter'],reason=group['exclude'],
                            paths=[p['path'] for p in excluded],layers=[p['layer'] for p in excluded]))
    if scope['opaque_w2']:
        missing.append(dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED', paths=scope['opaque_w2']))
    return dict(name=name, version=spec['version'], recovery=spec['recovery'], manifest=digest,
                service=owners.service, members=list(owners.members), placement=placement.identity if placement else None,
                binding=fingerprint([r['binding'] for r in rows]), scope=scope, missing=missing,
                calls_observed=False, executable=False, qualification_granted=False)
