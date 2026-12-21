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
from .service_projection_plan import installed
from .service_qsa_replicas import Inventory as QsaInventory, verify_sites


TEMPORARY_MODES = ('saturation', 'previous', 'requant')
TEMPORARY_ROLES = ('qsa', 'expert')


def service_plan(name, owners, sites):
    """Compile control expectations only from the selected binding and contract."""
    from .service_composite import ServicePlan
    spec = temporary_contract(name)
    require(len(sites) == len(owners.members) and all(
            s['rank'] == rank and s['boot'] == boot and s['name'] == name
            and all(s[role]['ticket'] for role in TEMPORARY_ROLES)
            for s,rank,boot in zip(sites, owners.members, owners.boots, strict=True)),
            'COMBINED_PLAN_MEMBERS')
    targets = (fingerprint((s['binding'], tuple(s[k]['ticket'] for k in TEMPORARY_ROLES))) for s in sites)
    return ServicePlan.bind(name, spec['version'], spec['recovery'], owners, TEMPORARY_ROLES, targets)


def temporary_contract(name):
    """Only reviewed adapters. A local contract is not an all-group permit."""
    from .service_projection_plan import contract_rows
    rows = [r for r in contract_rows() if r['name'] == name]
    require(len(rows) == 1 and rows[0]['mode'] in TEMPORARY_MODES,
            'COMBINED_PRIMITIVE')
    return rows[0]


def _declaration(name):
    digest, document = installed()
    spec = temporary_contract(name)
    # installed() already verifies every public/internal mapping and exact gain types.
    rows = [r for r in document['contracts'] if r['name'] == name]
    require(len(rows) == 1 and rows[0] == dict(spec, public=rows[0]['public']), 'COMBINED_PRIMITIVE')
    return digest, document['models']['q4'], spec


def _sites(plan, prefix):
    """Expand the installed logical set, independently of what a worker found."""
    require(prefix in ROOTS, 'COMBINED_ROOT')
    linear = plan['producer_binding']['model']
    formats = dict.fromkeys(linear['roles'], linear['format'])
    formats['experts'] = 'W4A8_DYNAMIC'
    paths = {}
    for family in plan['families']:
        role = family['role']
        require(role in formats and family['format'] == formats[role], 'COMBINED_UNKNOWN_FAMILY')
        for layer in family['layers']:
            key = role, layer
            require(key not in paths, 'COMBINED_DUPLICATE_TARGET')
            paths[key] = f'{prefix}.{layer}.' + SUFFIX[role]
    require({role for role, _ in paths} == set(formats), 'COMBINED_INCOMPLETE')
    return paths


def _proof(row, identity):
    # Tie the pair to the same boot, DP column, EP placement and selection.
    # This is a consistency digest for the control transaction, never a grant.
    return fingerprint(dict(identity=stamp(identity), name=row['name'], prefix=row['prefix'],
                            qsa=row['qsa']['witness'], expert=row['expert']['witness']))


def _same_instance(qsa, expert, digest, plan):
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
    for key, path in paths.items():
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
    digest, plan, _ = _declaration(name)
    _same_instance(qsa, expert, digest, plan)
    identity = qsa.identity
    row = dict(name=name, rank=identity['rank'], boot=identity['boot'], prefix=qsa.cache.prefix)
    for kind, inventory in (('qsa', qsa), ('expert', expert)):
        row[kind] = _site(inventory, name)
    row['binding'] = _proof(row, identity)
    return row


def _selection(plan, digest, paths, info, *, experts):
    keys = sorted(k for k in paths if (k[0] == 'experts') == experts)
    expected = fingerprint(dict(plan=digest, profile=plan['model'], scope=plan['scope'], roles=keys))
    require(info['manifest'] == digest and info['selection'] == expected, 'COMBINED_SELECTION')


def _linear(plan, digest, paths, qsa):
    _selection(plan, digest, paths, qsa, experts=False)
    cfg = plan['geometry']
    layers = sorted(i for role, i in paths if role == 'qkv')
    require(qsa['geometry'] == dict(layers=layers, q=cfg['num_attention_heads'],
                kv=cfg['num_key_value_heads'], dim=cfg['head_dim'],
                index=(cfg['indexer_n_heads'] + cfg['indexer_kv_heads']) * cfg['indexer_head_dim'])
            and layers == sorted(i for role, i in paths if role == 'qsa_index'),
            'COMBINED_QSA_GEOMETRY')
    for pair in qsa['readers']:
        i = pair['layer']
        require(pair['share_eligible'] is True and type(pair['hot']) is bool
                and pair['qkv'] == paths['qkv', i] and pair['index'] == paths['qsa_index', i],
                'COMBINED_QSA_READER')


def _closure(plan, digest, prefix, qsa, expert, spec):
    paths = _sites(plan, prefix)
    _linear(plan, digest, paths, qsa)
    require(expert['mode'] == spec['mode'] and expert['unit'] == spec['unit']
            and expert['variant'] == spec['version'], 'COMBINED_VARIANT')
    if spec['unit'] == 'producer':
        require(qsa.get('adapter') == plan['producer_binding']['adapter'], 'COMBINED_PRODUCER')
    else:
        # The borrowed-input adapter must see the actual QMM packet, not
        # publish a new encoding. Its two readers were verified by _linear.
        require(spec['unit'] == 'borrowed_input' and 'adapter' not in qsa,
                'COMBINED_BORROWED_INPUT')
    _selection(plan, digest, paths, expert, experts=True)
    cfg = plan['geometry']
    routed = sorted(i for role, i in paths if role == 'experts')
    require(expert['layers'] == routed and expert['paths'] == [paths['experts', i] for i in routed]
            and expert['hidden'] == cfg['hidden_size'] and expert['experts'] == cfg['num_experts']
            and expert['k'] == cfg['num_experts_per_tok'], 'COMBINED_EXPERT_READER')
    return dict(qsa=qsa['readers'], w13=expert['paths'],
                opaque_w2=[paths['experts', i] for i in expert['opaque_activation_layers']])


def preflight(rows, owners, identities, name):
    """Check the ordered Worker census. No historical or single-site fallback."""
    digest, plan, spec = _declaration(name)
    owners.verify_identities(identities)
    require(rows and len(rows) == len(owners.members), 'COMBINED_MEMBERS')
    prefix = rows[0]['prefix']
    qsa, expert = [], []
    for row, identity in zip(rows, identities, strict=True):
        require({'qsa', 'expert', 'binding'} <= row.keys() and
                row['rank'] == identity['rank'] and row['boot'] == identity['boot']
                and row['name'] == name and row['prefix'] == prefix
                and row['binding'] == _proof(row, identity), 'COMBINED_BINDING')
        a, b = row['qsa'], row['expert']
        require(a['role'] == b['role'] == plan['producer_binding']['role']
                and a['site'] == prefix + '.' + plan['producer_binding']['model']['module_glob']
                and b['dispatch'].get('column_return') == ('dp_tp.1' if len(identity['tp']) > 1 else None)
                and b['witness'] == location_identity(identity, b['site'], b['method'], b['ownership'],
                    dict(ticket=b['ticket'], dispatch=b['dispatch'])), 'COMBINED_EXPERT_WITNESS')
        qsa.append(a)
        expert.append(b)
    verify_sites(qsa, owners, identities, name)
    placement = verify_inputs(expert, owners, name, layered=True)
    scope = _closure(plan, digest, prefix, qsa[0]['dispatch'], expert[0]['dispatch'], spec)
    missing = []
    if scope['opaque_w2']:
        missing.append(dict(role='w2', reason='FUSED_SOURCE_UNEXPOSED', paths=scope['opaque_w2']))
    return dict(name=name, version=spec['version'], recovery=spec['recovery'], manifest=digest,
                service=owners.service, members=list(owners.members), placement=placement.identity,
                binding=fingerprint([r['binding'] for r in rows]), scope=scope, missing=missing,
                calls_observed=False, executable=False, qualification_granted=False)
