"""Read-only compatibility check of the live W8 and W4 persistent inventories.

Full scope requires one restart policy. The W8 inventory also serves a
separate snapshot exercise, whose recovery must never be mixed into this one.
"""
from copy import deepcopy
from dataclasses import dataclass, field

from .environment import fingerprint
from .service_combined_scope import _linear, _same_instance, _site, _sites
from .service_expert_domain import check_owner_ranges
from .service_expert_scale_write import SCALE_NAME
from .service_persistent_plan import check_write_scope, positions
from .service_persistent_spec import persistent_spec
from .service_projection import PROJECTIONS, PersistentOperands, require
from .service_projection_binding import stamp
from .service_projection_plan import installed
from .service_projection_snapshots import STRATEGY
from .service_qsa_replicas import verify_sites
from .service_snapshot_ownership import Owners


def declaration(name):
    digest, doc = installed()
    expected = persistent_spec(name)
    spec, = (s for s in doc['contracts'] if s['row'] == expected.row)
    require(name == spec['name'] and spec['mode'] == expected.mode
            and spec['version'] == expected.linear.version and spec['gain'] == expected.linear.gain
            and spec['recovery'] == STRATEGY, 'COMBINED_SCALE_PRIMITIVE')
    return digest, doc['models']['q4'], spec


def weight_layers(plan):
    entries = positions(plan)
    layers = tuple(sorted(i for role, i in entries if role == 'qkv'))
    require(layers and layers == tuple(sorted(i for role, i in entries if role == 'qsa_index')),
            'COMBINED_WEIGHT_CLOSURE')
    return layers


def _proof(row, identity, name):
    return fingerprint(dict(identity=stamp(identity), name=name, prefix=row['prefix'],
                            linear=row['qsa']['witness'], fields=row['fields'],
                            routed=row['sites'][persistent_spec(name).routed_name]['witness']))


def _linear_fields(cache, paths, name):
    """Inspect the same physical operand references without an undo-set budget."""
    result, writers = {}, set()
    for key, path in paths.items():
        if key[0] == 'experts':
            continue
        pin = cache.pins[key]
        module = pin.methods[0]
        require(getattr(module, 'scale_bias', None) is None, 'COMBINED_SCALE_UNKNOWN_DERIVATIVE')
        operands = PersistentOperands(module, PROJECTIONS[name]).operands()
        for label, tensor, layout in pin.pointers:
            if label not in operands:
                continue
            require(operands.pop(label) is tensor and tensor.is_contiguous() and not tensor.requires_grad
                    and tensor.storage_offset() == 0 and layout[2] == tensor.numel() * tensor.element_size(),
                    'COMBINED_SCALE_LAYOUT')
            writers.add((key, label))
            result[path + '.' + label] = dict(bytes=layout[2], encoding=str(tensor.dtype).removeprefix('torch.'))
        require(not operands, 'COMBINED_SCALE_UNBOUND')
    check_write_scope(cache.pins, writers)
    return result


def capture(qsa, resident, name):
    """Check live object identity and both storage scopes without creating an undo set."""
    from dcatpfi_tools.service_ep_resident import Resident
    digest, plan, spec = declaration(name)
    routed = persistent_spec(name).routed_name
    require(isinstance(resident, Resident) and resident.names == (routed,), 'COMBINED_SCALE_RESIDENT')
    paths = _same_instance(qsa, resident.inventory, digest, plan)
    cache, runner, identity, boot = resident.args
    require(cache is qsa.cache and runner is qsa.runner and identity == qsa.identity
            and boot == identity['boot'], 'COMBINED_SCALE_INSTANCE')
    sites = resident.sites((routed,))
    linear = _site(qsa, name)
    check_owner_ranges(cache, [i for role, i in paths if role == 'experts'], spec['mode'])
    group = identity['replica']
    row = dict(name=name, rank=identity['rank'], boot=boot, run=group['run'], engine=group['engine'],
               prefix=cache.prefix, qsa=linear, fields=_linear_fields(cache, paths, name), sites=sites,
               projection_inventory=deepcopy(resident.report))
    row['binding'] = _proof(row, identity, name)
    return row


def _check_fields(row, paths, hidden):
    if persistent_spec(row['name']).mode == 'weight':
        fields = {}
        for shard in row['qsa']['ownership']:
            for role, width in (('qkv', sum(shard['main']['columns'])),
                                ('qsa_index', shard['index']['columns'])):
                field = paths[role, shard['layer']] + '.weight'
                fields[field] = dict(bytes=hidden * width, encoding='int8')
        require(fields and row['fields'] == fields, 'COMBINED_WEIGHT_FIELDS')
        return
    # Index copies and TP slices can have different widths. Derived FP32
    # copies are optional, but any present copy must cover the complete scale.
    site = row['qsa']
    primary = {path + '.weight_scale' for (role, _), path in paths.items() if role != 'experts'}
    optional = {key + '_fp32' for key in primary}
    fields = row['fields']
    require(primary <= fields.keys() <= primary | optional, 'COMBINED_SCALE_FIELDS')
    for ownership in site['ownership']:
        layer = ownership['layer']
        for role, width in (('qkv', sum(ownership['main']['columns'])),
                            ('qsa_index', ownership['index']['columns'])):
            key = paths[role, layer] + '.weight_scale'
            derived = key + '_fp32'
            require(fields[key] == dict(bytes=width * 2, encoding='bfloat16')
                    and (derived not in fields or fields[derived] == dict(bytes=width * 4, encoding='float32')),
                    'COMBINED_SCALE_LAYOUT')


def preflight(rows, owners, identities, name, *, census, policy=None):
    """An explicit policy describes the intended scope. It cannot activate it."""
    from dcatpfi_tools.service_ep_resident import POLICY, review_sites
    digest, plan, spec = declaration(name)
    require(policy is None or type(policy) is str and policy == POLICY, 'COMBINED_SCALE_RESTART_EXPLICIT')
    require(Owners.bind(census, identities) == owners and rows and len(rows) == len(owners.members),
            'COMBINED_SCALE_CENSUS')
    variant = persistent_spec(name)
    branch = variant.routed_name
    prefix = rows[0]['prefix']
    paths = _sites(plan, prefix)
    for row, identity in zip(rows, identities, strict=True):
        require(row['name'] == name and row['prefix'] == prefix
                and row['rank'] == identity['rank'] and row['boot'] == identity['boot']
                and row['binding'] == _proof(row, identity, name), 'COMBINED_SCALE_BINDING')
        require(row['qsa']['site'] == prefix + '.' + plan['producer_binding']['model']['module_glob']
                and row['qsa']['role'] == plan['producer_binding']['role']
                and row['sites'][branch]['dispatch']['recovery'] == POLICY, 'COMBINED_SCALE_POLICY')
    linear = [row['qsa'] for row in rows]
    layers = weight_layers(plan) if variant.mode == 'weight' else None
    verify_sites(linear, owners, identities, name, weight_layers=layers)
    _linear(plan, digest, paths, linear[0]['dispatch'])
    routed = review_sites(census, identities, rows, branch)
    for row in rows:
        records = row['projection_inventory']['records']
        require({(r['role'], r['layer']): r.get('path') for r in records} == paths
                and all(not r['aliases'] and r['fused_widths'] is None for r in records),
                'COMBINED_SCALE_CLOSURE')
        _check_fields(row, paths, plan['geometry']['hidden_size'])
        require(row['fields'] == rows[0]['fields'], 'COMBINED_SCALE_DERIVATIVES')
    routed_paths = rows[0]['sites'][branch]['dispatch']['paths']
    missing = ['W8_RESTART_WRITER_AND_STOP_UNBOUND']
    if policy is None:
        missing.insert(0, 'UNIFIED_SCALE_RECOVERY_REQUIRED' if name == SCALE_NAME else 'UNIFIED_CODE_RECOVERY_REQUIRED')
    return dict(name=name, version=spec['version'], manifest=digest, service=owners.service,
                members=list(owners.members), binding=fingerprint([row['binding'] for row in rows]),
                linear_fields=deepcopy(rows[0]['fields']), routed_target=routed['target'],
                routed_paths=list(routed_paths),
                component_recovery=(dict(qsa=STRATEGY, expert=POLICY) if policy is None else
                                    dict(qsa=policy, expert=policy)), recovery=policy,
                missing=missing, counts_as_online_clean=False, restart_authorized=False,
                codes_unchanged_verified=False, calls_observed=False, executable=False,
                qualification_granted=False)


@dataclass(frozen=True)
class _RestartPlan:
    """In-process evidence anchor. It has no installer, releaser or restart capability."""
    policy: str
    expected: object
    member_bindings: tuple
    group: str
    enable: object
    controller: object = field(repr=False)
    transaction: object = field(repr=False)
    gate: object = field(repr=False)

    @property
    def binding(self):
        return fingerprint(self.member_bindings)


def _closed(controller, ctx, operation, *, terminal, before_isolation=False, name=SCALE_NAME):
    """Observe an existing hold. Never create or replace a marker, lease or RPC."""
    from dcatpfi_tools.service_dedicated import PairedControl
    from dcatpfi_tools.service_dedicated_gate import PairGate, registered_apis, check_registrations, read_record
    from dcatpfi_tools.service_transition_evidence import Transition
    require(type(controller) is PairedControl and type(ctx) is Transition and ctx.invalidate
            and not ctx.external and ctx.ranks == controller.owners.members == controller.members
            and ctx.service == controller.service == controller.owners.service
            and ctx.action == ('disable' if terminal else 'enable')
            and controller.resident and controller.resident_names == (persistent_spec(name).routed_name,)
            and not controller.single and not controller.v41 and controller.prefix
            and controller.owners == Owners.bind(controller.census, controller.identity)
            and controller.census['development_only'] is False, 'COMBINED_SCALE_DEDICATED')
    gate = controller.gate
    isolated = terminal and not before_isolation
    require(type(gate) is PairGate and gate.local is controller.d and gate.epoch == ctx.service
            and gate.failed is isolated and gate.quarantined is isolated
            and not (gate.root/'open').exists() and (gate.root/'isolated').exists() is isolated
            and gate.inflight == 0 and gate.accepted == gate.completed
            and gate.local.engine.get_num_unfinished_requests() == 0, 'COMBINED_SCALE_INGRESS')
    apis = registered_apis(gate.local.front, controller.census)
    check_registrations(gate.root, apis)
    require(apis == [gate.index] and gate.local.api_boot == controller.census['api_roster'][gate.index]['boot']
            and read_record(gate.root/'hold') == dict(service=ctx.service, action=ctx.action,
                operation=operation, stage='applied' if terminal else 'drained',
                key=[ctx.service, ctx.owner, ctx.generation, name]), 'COMBINED_SCALE_HOLD')
    if gate.check_ingress is not None:
        gate.check_ingress()


def declare_restart(controller, rows, ctx, *, policy):
    """Only before the first vote. All affected sites require a new generation.

    This records an explicit terminal policy for an already selected W4
    transaction. It cannot convert a running local task to a combined one.
    """
    from dcatpfi_tools.service_ep_commit import ColumnCommit
    from dcatpfi_tools.service_ep_resident import POLICY
    require(type(policy) is str and policy == POLICY, 'COMBINED_SCALE_RESTART_EXPLICIT')
    tx = controller.column_commit
    require(type(tx) is ColumnCommit and tx.phase == 'selected'
            and tx.ready is tx.applied is tx.attachments is None and controller.current is None
            and controller.failure is None, 'COMBINED_SCALE_TOO_LATE')
    group = tx.group
    from .service_composite import ServicePlan
    from .service_scale_plan import PERSISTENT_ROLES
    require(rows, 'COMBINED_SCALE_MEMBERS')
    spec = persistent_spec(rows[0]['name'])
    _closed(controller, ctx, group.operation, terminal=False, name=spec.name)
    owners = controller.owners
    scope = preflight(rows, owners, controller.identity, spec.name, census=controller.census, policy=policy)
    expected = ServicePlan.bind(spec.name, scope['version'], policy, owners, PERSISTENT_ROLES,
                                [row['binding'] for row in rows])
    require(group.name == spec.routed_name and tx.digest == group.digest and tx.groups == owners.tp
            and tx.members == tuple(zip(owners.members, owners.boots, strict=True))
            and group.restart_key == (ctx.service, ctx.owner, ctx.generation, spec.routed_name, ctx.prefix),
            'COMBINED_SCALE_GROUP')
    for b, identity, row in zip(group.bindings, controller.identity, rows, strict=True):
        report = row['projection_inventory']
        require(b[2] == stamp(identity) and b[4] == report['binding']
                and [layer[0] for layer in b[-1]] == [s['layer'] for s in report['expert_slots']['layers']],
                'COMBINED_SCALE_OWNER')
    return _RestartPlan(policy, expected, expected.targets, tx.digest, ctx, controller, tx, controller.gate)


def verify_joint_stop(plan, ctx, operation, receipts, *, prepared, applied, rows):
    """Verify a held disable before latching isolation, without changing any state.

    Use the original declare_restart plan and inventory rows. prepared and
    applied are the linear branch receipts from enable, in Owners.members order.
    Each disable receipt carries ctx.stamp(), operation, stage='applied', name,
    site, engine, rank, boot, ok, synchronized, binding=None, encoder,
    recovery_required=True and the full RestartScales.finish result including
    branches.linear and branches.expert. The expert stop is over the joint
    measurement, while the attached ballot still refers to the original W4 read.

    The caller retains the exclusive hold on success and on any exception.
    This does not prove consumption, cache disposal, restart or recovery.
    """
    from dcatpfi_tools.service_ep_resident import POLICY
    from .service_scale_plan import grant_scope
    from .service_scale_restart import verify_stops

    require(type(plan) is _RestartPlan and plan.policy == POLICY, 'COMBINED_SCALE_PLAN')
    ctl, tx = plan.controller, plan.transaction
    spec = persistent_spec(plan.expected.name)
    _closed(ctl, ctx, operation, terminal=True, before_isolation=True, name=spec.name)
    require(ctl.column_commit is tx and ctl.gate is plan.gate and ctl.failure is None
            and tx.phase == 'attached' and tx.digest == plan.group
            and tx.group.restart_key == (plan.enable.service, plan.enable.owner,
                                         plan.enable.generation, spec.routed_name, plan.enable.prefix)
            and spec.routed_key(ctl.current['key']) == tx.group.restart_key[:4]
            and ctl.pair == ('q4', ctl.census['width']) and ctl.groups == ctl.owners.tp
            and ctl.boots == {str(r): b for r, b in tx.members}
            and ctl.pinned['column_decision'] == tx.attachments
            and tuple(row['binding'] for row in rows) == plan.member_bindings,
            'COMBINED_SCALE_TRANSACTION')
    ctl.owners.phase(receipts, stage='applied', stamp=ctx.stamp(), operation=operation)
    plan.expected.check(receipts, 'COMBINED_SCALE_JOINT_STOP')
    linear, expert = [], []
    for r in receipts:
        branches = r.get('branches')
        require(r['name'] == spec.name and r['site'] == ctl.pinned['site']
                and r['binding'] is None and ctl.cache_ready(r)
                and all(r.get(k, False) is False for k in ('partial_write', 'traffic_released',
                                                         'cache_recovery_proven', 'qualification_granted'))
                and all(r.get(k) is True for k in ('stopped', 'restart_required', 'recovery_required',
                                                   'isolation_required'))
                and all(r.get(k) is False for k in ('restored', 'recovery_proven', 'release_allowed',
                                                    'restart_authorized', 'counts_as_online_clean')),
                'COMBINED_SCALE_JOINT_STOP')
        linear.append(branches['linear'])
        expert.append(branches['expert'])
    group = dict(owners=ctl.owners, identities=ctl.identity, rows=rows, census=ctl.census)
    # Recheck only the captured evidence. No new permission may be issued or
    # needed while stopping the old generation.
    scope = grant_scope(policy=plan.policy, **group)
    require(scope['site'] == ctl.pinned['site'] and scope['boots'] == ctl.boots
            and scope['witnesses'] == ctl.pinned['witnesses'], 'COMBINED_SCALE_PINNED')
    result = verify_stops(tx, ctx, operation, applied, linear, expert, prepared=prepared, **group)
    require(result['binding'] == plan.binding, 'COMBINED_SCALE_BINDING')
    reader_stops = []
    if any('linear_reader' in r for r in receipts) or any(i['hardware'] != 'cpu' for i in ctl.identity):
        from .service_scale_reader import verify_retired
        require(all(type(r.get('linear_reader')) is dict for r in receipts),
                'COMBINED_SCALE_MISSING_READER')
        reader_stops = [verify_retired(r['linear_reader'], stop, identity=identity)
                        for r,stop,identity in zip(receipts, linear, ctl.identity, strict=True)]
    return dict(result['routed'], binding=plan.binding, recovery=plan.policy,
                linear_readers=reader_stops,
                readbacks=result['initial'], measured=result['measured'], attachments=tx.attachments,
                linear_stops=result['group_digest'], joint_receipts=fingerprint(receipts),
                linear_stop_proven=True, routed_stop_proven=True, codes_unchanged_verified=spec.mode == 'weight_scale',
                scales_unchanged_verified=spec.mode == 'weight',
                worker_encoder_empty=all(ctl.cache_ready(r, empty=True) for r in receipts),
                outcome='restart_required', actual_consumption=None, restart_authorized=False,
                isolation_required=True, release_allowed=False, cache_recovery_proven=False)


def _terminal(plan, ctx):
    """Reconcile the controller's completed terminal operation without advancing it."""
    from dcatpfi_tools.service_ep_resident import POLICY
    require(type(plan) is _RestartPlan and plan.policy == POLICY
            and plan.expected.name == SCALE_NAME, 'COMBINED_SCALE_PLAN')
    ctl, tx = plan.controller, plan.transaction
    require(ctl.column_commit is tx and ctl.gate is plan.gate and tx.phase == 'restart_pending'
            and ctl.current['key'] == list(tx.group.restart_key[:4])
            and tx.groups == ctl.groups == ctl.owners.tp
            and ctl.boots == {str(r): b for r,b in tx.members}
            and all(b[2] == stamp(i) for b,i in zip(tx.group.bindings, ctl.identity, strict=True))
            and tx.group.restart_key == (plan.enable.service, plan.enable.owner,
                                         plan.enable.generation, SCALE_NAME, plan.enable.prefix)
            and tx.digest == tx.group.digest == plan.group and fingerprint(tx.applied) == tx.readbacks
            and ctl.pinned['column_decision'] == tx.attachments and tx.attachments,
            'COMBINED_SCALE_TRANSACTION')
    failure = ctl.failure
    operation = failure['operation']
    _closed(ctl, ctx, operation, terminal=True)
    tx.group.check_stop(ctx, operation)
    ev = failure['evidence']
    rows = ev['applied']
    ctl.owners.phase(rows, stage='applied', stamp=ctx.stamp(), operation=operation)
    require(all(r['name'] == SCALE_NAME and r['site'] == ctl.pinned['site'] and r['binding'] is None
                and r['restart_required'] is r['recovery_required'] is True
                and r['release_allowed'] is r['recovery_proven'] is False
                and r.get('partial_write', False) is False and ctl.cache_ready(r)
                for r in rows), 'COMBINED_SCALE_ROUTED_STOP')
    # ColumnCommit.stopped changes its phase. Reuse its pure verifier instead.
    proof = tx.group.stopped(tx.applied, [r['column_stop'] for r in rows], ctx=ctx, operation=operation)
    proof.update(readbacks=tx.readbacks, attachments=tx.attachments,
                 outcome='restart_required', release_allowed=False)
    require(ev['operation'] == operation and fingerprint(ev['recovery_hold']) == fingerprint(proof)
            and fingerprint({k: failure[k] for k in proof}) == fingerprint(proof),
            'COMBINED_SCALE_TERMINAL_MISMATCH')
    return operation, rows


def audit_stop(plan, ctx):
    """Legacy W4-only terminal audit. Never promote its stop to W8.

    The terminal path precedes the controller's normal cache reset. Empty
    Worker caches alone say nothing about each engine's prefix cache.
    """
    result = dict(stop_proven=False, routed_stop_proven=False, linear_stop_proven=False,
                  isolation_required=True, release_allowed=False, recovery_required=True,
                  recovery_proven=False, counts_as_online_clean=False, qualification_granted=False,
                  cache_recovery_proven=False, restart_authorized=False)
    try:
        operation, routed = _terminal(plan, ctx)
        result.update(routed_stop_proven=True, binding=plan.binding, recovery=plan.policy,
                      restart_required=True, operation=operation,
                      worker_encoder_empty=all(plan.controller.cache_ready(r, empty=True) for r in routed),
                      missing=['W8_RESTART_WRITER_AND_STOP_UNBOUND', 'REPLACEMENT_LOAD_AND_REBIND',
                               'CACHE_INVALIDATION', 'FRESH_INFERENCE'])
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        result.update(missing=['STOP_UNPROVEN'], reason=str(exc)[:160])
    return result
