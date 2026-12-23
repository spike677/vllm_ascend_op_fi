"""Compose the reviewed projection candidates at dedicated Worker startup.

Startup is a description, never a grant. Each activation revalidates both
bindings, including the boot-specific authorization, and holds both for
one generation. A local acceptance command retains its separate scope.
"""
from dataclasses import dataclass
import os

from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_projection_events import require
from fault_injection.b3.service_combined_scope import BASE_MODES, TEMPORARY_MODES, service_plan


def _projection(mode):
    name, = (n for n, c in CONTRACTS.items() if c.mode == mode and c.role.key == 'projection')
    return name


# Internal keys come from the product contracts. This is a reviewed set of
# adapters, not the (potentially wider) set of names present in an inventory.
SUPPORTED = tuple(map(_projection, BASE_MODES))
DECLARED = tuple(map(_projection, TEMPORARY_MODES))


def saturation():
    return _projection('saturation')


def names():
    """Explicit acceptance tasks retain the original single-name protocol."""
    from .service_dedicated_worker import combined, selected_service
    if 'DCAT_DEDICATED_TASK' in os.environ or not combined():
        return (saturation(),)
    return DECLARED if selected_service() is not None else SUPPORTED


def site(name):
    from .service_dedicated_worker import COMBINED_SITE
    require(name in DECLARED, 'COMBINED_NAME')
    return COMBINED_SITE if name == saturation() else f'q4.{CONTRACTS[name].mode}.combined.1'


@dataclass(frozen=True)
class Pair:
    linear: object
    expert: object

    def inventories(self,name):
        from fault_injection.b3.service_combined_scope import projected_axes, pinned_axis
        cache=self.linear.cache
        expected=projected_axes(cache.declaration,cache.prefix,**pinned_axis(self.linear,name))
        available=dict(qsa=self.linear,expert=self.expert)
        require(expected.keys()<=available.keys(),'COMBINED_ADAPTER')
        return {k:available[k] for k in expected}

    def receipt(self, name=None):
        from fault_injection.b3.service_combined_scope import capture
        name = saturation() if name is None else name
        require(name in DECLARED, 'COMBINED_NAME')
        return capture(self.linear, self.expert, name)

    def session(self, receipt):
        """Construct unarmed local adapters. No step or grant is issued here."""
        from fault_injection.b3.service_combined_session import CombinedSession, temporary_plan
        from fault_injection.b3.service_qsa_replicas import ProducerBinding
        from fault_injection.b3.service_expert_binding import GroupedBinding
        name = receipt.get('name')
        require(name in names() and receipt == self.receipt(name), 'COMBINED_STALE')
        factories={'qsa':ProducerBinding,'expert':GroupedBinding}
        bindings={k:factories[k](inv.runner,inv.targets[name],inv.ops)
                  for k,inv in self.inventories(name).items()}
        return CombinedSession(*temporary_plan(bindings,self.linear))


def bind(primary):
    """Reuse the already pinned model and the primary inventory on this Worker."""
    from fault_injection.b3 import service_qsa_replicas as qsa, service_expert_binding as ep
    from .service_ep_temporary import LayerSession
    from .service_ep_stack_call import ColumnLayerSession
    args = primary.runner, primary.identity, primary.cache, primary.ops
    columns = len(primary.identity['tp']) > 1
    reader = ColumnLayerSession if columns else LayerSession
    require(any(n in primary.targets for n in names()), 'COMBINED_NAME')
    if type(primary) is qsa.Inventory:
        return Pair(primary, ep.Inventory(*args, names=ep.EP_ALL, ep_reader=reader, ep_layers=True))
    require(type(primary) is ep.Inventory and primary.adapter is reader, 'COMBINED_PRIMARY')
    cohort=qsa.QUERY_NAMES if qsa.SCALE_PREDECESSOR in names() else qsa.TRANSIENT
    return Pair(qsa.Inventory(*args, names=cohort, combined=True), primary)


def startup(worker):
    """Never make one unavailable companion disable a valid independent site."""
    inv = worker._dcat_producers
    selected = names()
    if not any(n in inv.targets for n in selected):
        return None
    if not hasattr(worker, '_dcat_combined'):
        def missing(exc):
            return dict(rank=inv.identity['rank'], boot=inv.epoch,
                        reason=type(exc).__name__ + ' ' + str(exc)[:150])
        errors = (ValueError, RuntimeError, TypeError, AttributeError, IndexError, KeyError, ImportError, OSError)
        try:
            pair = bind(inv)
        except errors as exc:
            pair, reports = None, {name: missing(exc) for name in selected}
        else:
            reports = {}
            for name in selected:
                if CONTRACTS[name].mode=='previous_scale' and name not in pair.linear.targets:
                    # Only a proven lack of independently readable shared pairs is
                    # local to this operation. Other binding errors remain fatal.
                    if not any(r['share_eligible'] for _,_,r in pair.linear.layers):
                        reports[name]=dict(rank=inv.identity['rank'],boot=inv.epoch,
                                           reason='PREDECESSOR_NO_SEPARATE_SHARED_READER')
                        continue
                try:
                    reports[name] = pair.receipt(name)
                except errors as exc:
                    reports[name] = missing(exc)
        worker._dcat_combined = (pair, reports if len(selected) > 1 else reports[saturation()])
    return worker._dcat_combined[1]


def startup_item(bundle, name):
    """Select exactly one boot receipt. A legacy record only describes saturation."""
    require(name in DECLARED and type(bundle) is dict, 'COMBINED_MEMBERS')
    item = bundle if name == saturation() and 'rank' in bundle else bundle.get(name)
    require(type(item) is dict and (item.get('name') == name or
            ('name' not in item and item.get('reason'))), 'COMBINED_STALE')
    return item


def assess(rows, owners, identities, name=None):
    from fault_injection.b3.service_combined_scope import preflight
    name = saturation() if name is None else name
    result = dict(name=name, stage='startup', declared='all_applicable_positions',
                  calls_observed=False, qualification_granted=False, executable=False)
    try:
        require(len(rows) == len(owners.members) == len(identities)
                and all(type(row) is dict for row in rows), 'COMBINED_MEMBERS')
        rows = [startup_item(row, name) for row in rows]
        require(all(v.get('rank') == x['rank'] and v.get('boot') == x['boot']
            for v, x in zip(rows, identities, strict=True)), 'COMBINED_MEMBERS')
        gaps = [dict(rank=r['rank'], reason=r['reason']) for r in rows if r.get('reason')]
        if gaps:
            return dict(result, missing=gaps, reason='COMBINED_BINDING_INCOMPLETE')
        census = preflight(rows, owners, identities, name)
        # Only the reviewed binding set belongs in the API response. Omit
        # individual Worker identities, storage descriptors and tickets.
        return dict(result, binding=census['binding'], recovery=census['recovery'],
                    scope=census['scope'], missing=census['missing'], version=census['version'],
                    reason='COMBINED_SOURCE_INCOMPLETE' if census['missing'] else 'COMBINED_EXECUTION_UNVERIFIED')
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError) as exc:
        return dict(result, reason='COMBINED_BINDING_INCOMPLETE', missing=[dict(reason=str(exc)[:150])])

def _linear_status(report, readers, engine, *, mode=None):
    """Read only live producer counters. Detail retention is independent of work."""
    axis, events = report['replica_axis'], report['events']
    steps = report['steps']
    paths = {entry[key] for entry in readers for key in ('qkv','index')}
    joint={entry['qkv'] for entry in readers if entry.get('fused')}
    require(report.get('joint_reads',{})=={p:steps for p in joint}
            and all(type(n) is int for n in report.get('joint_reads',{}).values())
            and (not joint or mode in ('saturation','requant')), 'COMBINED_JOINT_READS')
    require(axis['engine'] == engine and type(steps) is int and steps >= 0
            and steps == len(axis['steps']) + axis['omitted'] == events.get('steps',0)
            and type(axis['omitted']) is int and axis['omitted'] >= 0, 'COMBINED_AXIS')
    qrows = report['valid_rows']
    seen = sum(sum(t['counts']) for t in axis['steps'])
    valid = next(iter(qrows.values()),0)
    require(type(valid) is int and valid >= seen + axis['omitted']
            and (valid == seen if not axis['omitted'] else True)
            and len(paths)+len(joint) == len(readers)*2 and len(readers)>0
            and qrows == {p:valid for p in paths if steps}
            and report['physical_reads'] == {p:steps for p in paths if steps},
            'COMBINED_READER_PREFIX')
    count = steps*len(paths)
    hits = events.get('changed_reads',0)
    require(type(hits) is int and 0<=hits<=count
            and count == report['readers'] == events.get('readers',0) == events.get('declared_reads',0)
            and count == events.get('producers',0) + report['routes'].get('shared',0)
            and events.get('producers',0) == events.get('closed_producers',0)
            and events.get('valid_rows_read',0) == valid*len(paths)
            and report['attempts'] == dict(attempts=count,hits=hits,consumed=count,skips=count-hits,failed=0),
            'COMBINED_READER_COUNTS')
    if mode == 'previous_scale':
        from fault_injection.b3.service_quant_roles import verify_scale_edge
        verify_scale_edge(report,readers)
    if mode in ('transfer','shared_int8'):
        changed=report['changed_rows']
        require(changed.keys()==qrows.keys() and all(type(n) is int and 0 <= n <= valid
                for n in changed.values()), 'COMBINED_DELTA_ROWS')
        if mode == 'transfer':
            # Consumer-only scaling must account for every active read, even
            # when another QMM takes a shorter prefix of the physical rows.
            require(events.get('intact_pairs',0)==count and hits==count
                    and events.get('scaled_rows',0)==sum(changed.values())==valid*len(paths),
                    'COMBINED_TRANSFER_ROWS')
        else:
            # Each observed difference must belong to a producer with at least
            # two distinct inputs. A TP copy or an idle peer is not a batch.
            multi=report['multi_changed_rows']
            require(set(multi)<=set(changed) and all(multi.get(p,0)==v for p,v in changed.items())
                    and all(report['multi_reads'].get(p,0)>0 for p,v in changed.items() if v),
                    'COMBINED_SHARED_DOMAIN')
    if mode == 'previous':
        # Each real read borrows at most one code row per non-singleton
        # request. A matching pair of codes is eligible but is not a hit.
        # Retained frames may cover only a prefix of the running counters.
        prefix = len(paths) * sum(n > 1 for step in axis['steps'] for n in step['counts'])
        eligible, borrowed, restored, intact = (events.get(key, 0) for key in (
            'eligible_pairs', 'borrowed_rows', 'restored_rows', 'intact_pairs'))
        changed = report['changed_rows']
        require(all(type(n) is int for n in (eligible, borrowed, restored, intact))
                and eligible % len(paths) == 0
                and prefix <= eligible <= prefix + len(paths) * ((valid - seen) // 2)
                and hits <= borrowed == restored <= eligible and bool(hits) == bool(borrowed)
                and intact == count and changed.keys() == qrows.keys()
                and all(type(n) is int and 0 <= n <= eligible // len(paths) for n in changed.values())
                and sum(changed.values()) == borrowed, 'COMBINED_BORROW_RESTORE')
    return valid,steps


def joined_status(rows, sites, owners, identities, *, key, operation, details=None, plan=None):
    """Reconcile both branches under a single binding, without expanding TP copies.

    Called after collecting Worker snapshots. A bad report must not prevent
    independent rollback. The caller retains the service lease until the
    original binding has been cleaned or isolated.
    """
    from fault_injection.b3.environment import fingerprint
    from fault_injection.b3.service_combined_scope import preflight
    from fault_injection.b3.service_expert_replica import verify_inputs
    from fault_injection.b3.service_expert_layers import layer_packets
    require(len(key)==4 and key[0]==owners.service and key[1] and type(key[2]) is int and key[2]>0
            and key[3] in DECLARED and type(operation) is str and operation
            and len(rows)==len(owners.members), 'COMBINED_STATUS_SCOPE')
    name = key[3]
    mode = CONTRACTS[name].mode
    expected = service_plan(name,owners,sites,profile=identities[0]['profile'])
    require(plan is None or plan == expected, 'COMBINED_PLAN_DRIFT')
    (plan or expected).check(rows, 'COMBINED_STATUS_MEMBER')
    census = preflight(sites, owners, identities, name)
    experts = [site['expert'] for site in sites] if 'expert' in expected.roles else []
    placement = verify_inputs(experts, owners, name, layered=True) if experts else None
    schedules = {}
    linear_totals = []
    raw = []
    grouped = {}
    for row, site, identity in zip(rows, sites, identities, strict=True):
        require(row['rank']==site['rank'] and row['boot']==site['boot'] and row['key']==list(key)
                and row['operation']==operation,
                'COMBINED_STATUS_MEMBER')
        for branch, report in row['branches'].items():
            require(report['ticket']==site[branch]['ticket'] and not report['idle'] and report['pins']>0
                    and not report['open_step'] and not report['recovery_required']
                    and not report['first_failure'] and not report['rejected']
                    and not report['attempts']['failed'], 'COMBINED_STATUS_UNRESOLVED')
        engine = identity['replica']['engine']
        if 'qsa' in expected.roles:
            local=_linear_status(row['branches']['qsa'],census['scope']['qsa'],engine,mode=mode)
        if not experts:
            linear=row['branches']['qsa']
            require(grouped.setdefault(engine,local)==local
                    and schedules.setdefault(engine,linear['replica_axis'])==linear['replica_axis'],
                    'COMBINED_SOURCE_DRIFT')
            linear_totals.append(dict(rank=row['rank'],qsa_reads=linear['readers'],
                                      qsa_changed_reads=linear['attempts']['hits']))
            continue
        ep = row['branches']['expert']
        if 'qsa' not in expected.roles:
            require(ep['stream'] and type(ep['stream'][0]['local_tokens']) is int
                    and ep['stream'][0]['local_tokens']>=0,'COMBINED_EXPERT_SCHEDULE')
            local=(ep['stream'][0]['local_tokens'],ep['steps'])
        require(grouped.setdefault(engine, local)==local and len(ep['stream'])==len(census['scope']['w13'])
                and all(s['local_tokens']==local[0] for s in ep['stream']), 'COMBINED_SOURCE_DRIFT')
        raw.append(ep)
    if not experts:
        return dict(key=list(key),operation=operation,binding=census['binding'],members=linear_totals,
                    effective_tokens=sum(x[0] for x in grouped.values()),missing=census['missing'],
                    planned_roles=list(expected.roles),qualification_granted=False)
    epoch = fingerprint([list(key),operation,placement.identity])
    join, opts = layer_packets, {}
    if len(owners.tp[0])>1:
        from fault_injection.b3.service_expert_join import GatherColumns
        from .service_ep_stack_call import stack_packets
        join, opts = stack_packets, dict(columns=GatherColumns(owners,identities),owners=owners,name=name)
    joined = join(raw,placement,owners.members,epoch=epoch,k=experts[0]['dispatch']['k'],
                  paths=census['scope']['w13'],mode=mode,**opts)
    if details is not None:
        details.extend(joined)
    totals = []
    for row, routed in zip(rows,joined,strict=True):
        linear = row['branches'].get('qsa')
        require(not routed['pending_join'] and not routed['attempts']['failed'], 'COMBINED_EXPERT_JOIN')
        # These are different counting units. Never label their sum as tokens.
        totals.append(dict(rank=row['rank'],qsa_reads=linear['readers'] if linear else 0,
                           qsa_changed_reads=linear['attempts']['hits'] if linear else 0,
                           expert_changed_calls=routed['attempts']['hits'],
                           expert_reads=routed['readers'], remote_to_idle=routed['remote_to_idle'],
                           expert_pairs=routed['active_pairs']))
    return dict(key=list(key),operation=operation,binding=census['binding'],members=totals,
                effective_tokens=sum(x[0] for x in grouped.values()), missing=census['missing'],
                **({'planned_roles':list(expected.roles)} if 'qsa' not in expected.roles else {}),
                qualification_granted=False)

def selection(controller, records, name=None):
    """Revalidate the pinned pair and the one grant for its union."""
    from fault_injection.b3.service_admission import permit
    from fault_injection.b3.service_combined_scope import preflight
    members = controller.members
    name = saturation() if name is None else name
    require(name in names() and tuple(records) == members, 'COMBINED_MEMBERS')
    sites = [records[r] for r in members]
    census = preflight(sites, controller.owners, controller.identity, name)
    descriptions = getattr(controller, 'combined_by_name', None)
    startup_proof = (descriptions.get(name) if descriptions is not None else
                     getattr(controller, 'combined_startup', None) if name == saturation() else None)
    location = site(name)
    require(startup_proof and startup_proof.get('name') == name and
            startup_proof.get('binding') == census['binding']
            and all(s['site'] == location and s['witness'] == s['binding'] for s in sites),
            'COMBINED_STALE')
    grants = {permit(name, s['binding'], s['rank'], members, controller.boots) for s in sites}
    require(len(grants) == 1 and all(s['permit'] in grants for s in sites), 'COMBINED_PERMIT')
    return dict(site=location, permit=grants.pop(), target=census['binding'],
                discovery={str(r): s for r, s in records.items()},
                readers=dict(qsa=census['scope']['qsa'], missing=census['missing'],
                             **(dict(expert=sites[0]['expert']['dispatch']['readers'])
                                if 'expert' in sites[0] else dict(scale_edge=census['scope']['scale_edge']))))


def _verify_readbacks(rows, sites, owners):
    from fault_injection.b3.service_qsa_replicas import verify_copies
    snapshots = []
    for row in rows:
        rank = row['rank']
        target = sites[str(rank)]['qsa']
        branch = row['branches']['qsa']
        raw = branch['unmodified']
        layout = target['dispatch']['operand_layout']
        require(branch.get('scope') == target['ticket']
                and all(type(raw.get(k)) is int and raw[k] > 0 for k in ('count', 'bytes'))
                and {k: raw.get(k) for k in ('count', 'bytes', 'layout')} == layout,
                'COMBINED_READBACK_LAYOUT')
        snapshots.append(dict(branch, rank=rank, boot=row['boot']))
    verify_copies(snapshots, owners)


def verify_prepared(rows, sites, owners, name=None, *, plan=None, profile=None):
    """Check replicated QSA data and rank-local expert shards, never compare one to the other."""
    from fault_injection.b3.service_expert_binding import prepared_shards
    def branch(label):
        return [dict(r['branches'][label], rank=r['rank'], boot=r['boot']) for r in rows]
    name = saturation() if name is None else name
    require(name in DECLARED and set(sites) == set(map(str, owners.members))
            and all(s['name'] == name for s in sites.values()), 'COMBINED_DRAIN')
    expected = service_plan(name, owners, [sites[str(r)] for r in owners.members],profile=profile)
    require(plan is None or plan == expected, 'COMBINED_PLAN_DRIFT')
    (plan or expected).check(rows, 'COMBINED_DRAIN')
    require(all(v['ready'] is True for r in rows for v in r['branches'].values()), 'COMBINED_DRAIN')
    if 'qsa' in expected.roles:
        _verify_readbacks(rows, sites, owners)
    if 'expert' not in expected.roles:
        return
    args = dict(route_owners=owners, column_name=name) if len(owners.tp[0]) > 1 else {}
    require(prepared_shards(branch('expert'), {r: s['expert'] for r, s in sites.items()},
                            owners.members, **args), 'COMBINED_EXPERT_SHARDS')


def reconcile(controller, samples):
    plan = getattr(controller, '_active_plan', None)
    require(plan is not None, 'COMBINED_PLAN_MISSING')
    sites = [controller.active_discovery[str(r)] for r in controller.members]
    details = []
    summary = joined_status(samples, sites, controller.owners, controller.identity,
                            key=controller.current['key'], operation=controller.held[0]['operation'],
                            details=details, plan=plan)
    if 'expert' not in plan.roles:
        for sample in samples:
            linear=sample['branches']['qsa']
            sample.update(steps=linear['steps'],attempts=dict(linear['attempts']),count_unit='reader_events')
        return summary
    for sample, routed in zip(samples, details, strict=True):
        # Keep raw Worker reports replayable. Only copy aggregate fields, never
        # duplicate the wire payload or count a TP replica as a business request.
        linear = sample['branches'].get('qsa')
        sample['expert_totals'] = {k: routed[k] for k in (
            'readers', 'active_pairs', 'changed', 'per_engine', 'from_peer',
            'remote_to_idle', 'adjacent', 'experts_seen', 'dispatch_steps',
            'attempts', 'pending_join', 'orders_sha256')}
        sample['steps'] = routed['steps']
        sample['attempts'] = {k: linear['attempts'][k] + routed['attempts'].get(k, 0)
                              for k in linear['attempts']} if linear else dict(routed['attempts'])
        sample['count_unit'] = 'reader_events'
    return summary


def finish(controller, applied):
    """Validate the original two operands on every member after detaching both hooks."""
    from .service_dedicated import require_idle
    sites = [controller.active_discovery[str(r)] for r in controller.members]
    expected = service_plan(controller.current['key'][3],controller.owners,sites,
                            profile=controller.identity[0]['profile'])
    plan = getattr(controller, '_active_plan', None)
    require(plan == expected, 'COMBINED_PLAN_DRIFT')
    plan.check(controller.held, 'COMBINED_CLEAN_OWNER')
    plan.check(applied, 'COMBINED_CLEAN_OWNER')
    if 'qsa' in expected.roles:
        _verify_readbacks(controller.held, controller.active_discovery, controller.owners)
    for row, original in zip(applied, controller.held, strict=True):
        for label, proof in row['branches'].items():
            require_idle(proof)
            if CONTRACTS[expected.name].mode=='previous_scale':
                require(proof.get('scale_history_released') is True,'PREDECESSOR_RELEASE')
            require(proof['operands'] == original['branches'][label]['unmodified']
                    and proof['scope'] == controller.active_discovery[str(row['rank'])][label]['ticket'],
                    'COMBINED_CLEAN_OPERANDS')
    return reconcile(controller, [r['final'] for r in applied])


def compact(evidence, members):
    """Reuse verified frame prefixes only within one clean response."""
    from fault_injection.b3.service_expert_layers import reference_clean
    prepared, applied = evidence['prepared_workers'], evidence['applied']
    def expert(row):
        return dict(row['branches']['expert'], **row['expert_totals'])
    reduced = reference_clean(dict(
        prepared_workers=[dict(x, report=expert(x['report'])) for x in prepared],
        applied=[dict(x, final=expert(x['final'])) for x in applied]), members=members)
    out = []
    for row, ref in zip(prepared, reduced['prepared_workers'], strict=True):
        report = row['report']
        ep = dict(report['branches']['expert'], frames=ref['report']['frames'],
                  frame_source=ref['report']['frame_source'])
        out.append(dict(row, report=dict(report, branches=dict(report['branches'], expert=ep))))
    return dict(evidence, prepared_workers=out)

@dataclass(frozen=True)
class ScalePair:
    """Keep terminal bindings separate from the switchable, temporary inventory."""
    linear: object
    resident: object
    name: str

    @staticmethod
    def selection(names):
        """Compute the W8 closure from all requested contracts before checking any EP owner."""
        from fault_injection.b3 import service_qsa_replicas as qsa
        from fault_injection.b3.service_persistent_spec import persistent_spec
        from fault_injection.b3.service_combined_scales import declaration, weight_layers
        specs = tuple(persistent_spec(name) for name in names)
        require(specs and all(s.linear_name in qsa.local.PERSISTENT for s in specs), 'PERSISTENT_OWNER')
        layers = {i for s in specs if s.mode == 'weight' for i in weight_layers(declaration(s.name)[1])}
        if layers:
            return qsa.local.PERSISTENT, tuple(sorted(layers))
        require(all(s.mode == 'weight_scale' for s in specs), 'PERSISTENT_WEIGHT_LAYERS')
        return qsa.SCALES, None

    @staticmethod
    def inventory(primary, selection):
        from fault_injection.b3 import service_qsa_replicas as qsa
        cohort, layers = selection
        return qsa.Inventory(primary.runner, primary.identity, primary.cache, primary.ops,
                             names=cohort, weight_layers=layers)

    @classmethod
    def bind(cls, primary, report, *, name=None, linear=None):
        from fault_injection.b3.service_persistent_spec import SCALE_NAME, persistent_spec
        from .service_ep_resident import Resident
        runner, identity, cache, ops = primary.runner, primary.identity, primary.cache, primary.ops
        spec = persistent_spec(SCALE_NAME if name is None else name)
        if linear is None:
            linear = cls.inventory(primary, cls.selection((spec.name,)))
        require(linear.cache is cache and linear.runner is runner and linear.ops is ops
                and linear.identity == identity and spec.linear_name in linear.targets, 'PERSISTENT_OWNER')
        return cls(linear, Resident(cache, runner, identity, ops, report,
                                   names=(spec.routed_name,)), spec.name)

    def receipt(self):
        from fault_injection.b3.service_combined_scales import capture
        return capture(self.linear, self.resident, self.name)

    def session(self, receipt, ctx, operation, grant, group, *, policy):
        from fault_injection.b3.service_composite import CompositeSession
        from fault_injection.b3.service_scale_plan import RestartScales
        from fault_injection.b3.service_scale_restart import LinearScaleRestart
        require(self.receipt() == receipt, 'COMBINED_SCALE_STALE')
        work = LinearScaleRestart(self.linear, self.resident, receipt, policy=policy)
        transaction = RestartScales(work, ctx, operation, grant, group)
        return CompositeSession(transaction.plan(), self.linear.runner)


def persistent_startup(worker):
    """One census and one boot-local target table. No permission or snapshot."""
    from .service_discovery import projection_sites
    from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES, persistent_spec
    primary = worker._dcat_producers
    errors = (ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError, ImportError, OSError)
    def missing(reason):
        return dict(rank=primary.identity['rank'], boot=primary.epoch, reason=reason)

    selection, code_error = None, None
    try:
        selection = ScalePair.selection(PERSISTENT_NAMES)
    except errors as exc:
        code_error = missing(type(exc).__name__ + ' ' + str(exc)[:150])
    request = frozenset(PERSISTENT_NAMES), selection
    previous = getattr(worker, '_dcat_persistent', None)
    if previous is not None:
        owner, cached, previous_request = previous
        same = request == previous_request
        stale = (owner is not primary or primary.cache.revoked or primary.epoch != primary.identity['boot']
                 or any(row['boot'] != primary.epoch or row['rank'] != primary.identity['rank']
                        or (pair is not None and (pair.linear.runner is not primary.runner
                            or pair.linear.cache is not primary.cache or pair.linear.ops is not primary.ops))
                        for pair, row in cached.values()))
        # Never replace a table while a previous binding may be in use.
        if stale or (not same and (getattr(worker, '_dcat_binding', None) is not None
                or any(pair and (pair.resident.phase != 'idle' or pair.resident.binding is not None)
                       for pair, _ in cached.values()))):
            return {n: missing('COMBINED_SCALE_STALE') for n in PERSISTENT_NAMES}
        if same:
            return {n: cached[n][1] for n in PERSISTENT_NAMES}

    pairs, detail = {}, {}
    try:
        projection_sites(worker, (), detail)
        require('projection_inventory' in detail, 'COMBINED_SCALE_INVENTORY')
    except errors as exc:
        return {n: missing(str(exc)[:150]) for n in PERSISTENT_NAMES}
    # A failed code selection can still allow the independent scale-only
    # cohort. Never retry the weight operation on a narrower selection.
    if selection is not None:
        try:
            linear = ScalePair.inventory(primary, selection)
        except errors as exc:
            if selection[1] is None:
                return {n: missing(str(exc)[:150]) for n in PERSISTENT_NAMES}
            code_error = missing(type(exc).__name__ + ' ' + str(exc)[:150])
    if code_error is not None:
        scales = tuple(n for n in PERSISTENT_NAMES if persistent_spec(n).mode == 'weight_scale')
        if scales:
            try:
                linear = ScalePair.inventory(primary, ScalePair.selection(scales))
            except errors as exc:
                return {n: missing(str(exc)[:150]) if n in scales else code_error for n in PERSISTENT_NAMES}
    for name in PERSISTENT_NAMES:
        if code_error is not None and persistent_spec(name).mode == 'weight':
            pairs[name] = None, code_error
            continue
        try:
            pair = ScalePair.bind(primary, detail['projection_inventory'], name=name, linear=linear)
            report = pair.receipt()
        except errors as exc:
            pair, report = None, missing(type(exc).__name__ + ' ' + str(exc)[:150])
        pairs[name] = pair, report
    worker._dcat_persistent = primary, pairs, request
    return {n: pairs[n][1] for n in PERSISTENT_NAMES}


def assess_persistent(rows, owners, identities, census, name):
    """Describe the restart policy separately from permission and recovery."""
    from fault_injection.b3.service_combined_scales import preflight
    from fault_injection.b3.service_persistent_spec import persistent_spec
    from .service_ep_resident import POLICY
    variant = persistent_spec(name)
    execution_scope = variant.execution_scope
    result = dict(name=name, stage='startup', declared='all_applicable_positions',
                  recovery=POLICY, restart_authorized=False, calls_observed=False,
                  execution_scope=execution_scope,
                  counts_as_online_clean=False, variant=variant.describe(),
                  executable=False, qualification_granted=False)
    try:
        require(len(rows) == len(owners.members) and all(type(x) is dict and
                x['rank'] == rank and x['boot'] == boot for x,rank,boot in
                zip(rows, owners.members, owners.boots, strict=True)), 'COMBINED_SCALE_MEMBERS')
        gaps = [dict(rank=row['rank'], reason=row['reason']) for row in rows if row.get('reason')]
        if gaps:
            return dict(result, missing=gaps, reason='COMBINED_SCALE_BINDING_INCOMPLETE')
        evidence = preflight(rows, owners, identities, name, census=census, policy=POLICY)
        return dict(result, binding=evidence['binding'], manifest=evidence['manifest'],
                    version=evidence['version'], reason='COMBINED_SCALE_TERMINAL_CONTROL_REQUIRED',
                    linear_fields=len(evidence['linear_fields']), expert_layers=len(evidence['routed_paths']),
                    missing=[dict(reason='COMBINED_SCALE_TERMINAL_CONTROL_REQUIRED')])
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError) as exc:
        return dict(result, reason='COMBINED_SCALE_BINDING_INCOMPLETE', missing=[dict(reason=str(exc)[:150])])