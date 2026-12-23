"""Worker-local lifecycle for jointly bound temporary projections.

The dedicated controller must hold admission closed and verify both scopes,
the operation, all Workers, cache treatment and the global barrier. This
module neither requests permission nor resumes traffic. QSA owns the runner.
The W4 AllGather stack owns MLP and dispatcher hooks, including dummy calls.
"""
from .environment import fingerprint
from .service_catalogue import CONTRACTS
from .service_expert_binding import GroupedBinding
from .service_projection_events import require
from .service_qsa_replicas import ProducerBinding, Session


from .service_composite import CompositePlan, CompositeSession


class TemporaryProjection:
    def __init__(self, branches, roles, inventory):
        from .service_combined_scope import temporary_contract
        self.roles=roles
        self.inventory=inventory
        names = {b.target.scope.name for b in branches.values()}
        require(len(names) == 1, 'COMBINED_SCOPE')
        self.method = temporary_contract(names.pop())['recovery']
        self._bound = tuple((b.target, b.adapter) for b in branches.values())

    def check_exclusions(self, live=None):
        inv=self.inventory
        if inv.exclusions:
            from .service_qsa_prebound import fused_exclusions
            active=()
            if live is not None and inv.visible_pairs(live.name):
                reader=live.branches['qsa'].live
                require(reader is not None,'COMBINED_FUSED_DRIFT')
                reader.check_joint()
                reader.dispatch.check_targets(reader.pins)
                active=tuple(x['layer'] for x in inv.fusions)
            require(fused_exclusions(inv.cache,live=active)==inv.exclusions,'COMBINED_EXCLUSION_DRIFT')

    def check_entry(self, session):
        self.check_exclusions()
        inv=self.inventory
        require(session.runner.execute_model == inv.execute and session.runner.prepare_inputs == inv.prepare
                and all(b.target is target and b.adapter is adapter and b.ops is inv.ops
                        and b.target.inventory.cache is inv.cache and b.key is b.live is None
                        for b, (target, adapter) in zip(session.branches.values(), self._bound, strict=True)),
                'COMBINED_ENTRY_DRIFT')

    def install_context(self, session, label, key):
        from contextlib import nullcontext
        from .service_ep_capability import paired_activation
        if label == 'expert' and 'qsa' in session.branches:
            return paired_activation(session.branches['qsa'], session.branches['expert'], key)
        return nullcontext()

    def installed(self, session, key, operation):
        if 'expert' not in self.roles:
            reader=session.branches['qsa']
            require(reader.key==key and reader.live.dispatch.history is not None,'COMBINED_INSTALL')
            return
        expert = session.branches['expert']
        epoch = fingerprint([list(key), operation, expert.target.inventory.placement.identity])
        require(expert.live.epoch == epoch, 'COMBINED_INSTALL')

    def live(self, session):
        pins = set()
        for branch in session.branches.values():
            live = branch.live
            if (live.persistent is not None
                    or live.thread is not None or live.pending is not None or live.frame is not None):
                return False
            for obj, name, *_ in live.pins:
                slot = (id(obj), name)
                if slot in pins:
                    return False
                pins.add(slot)
        return True

    def audit(self, session, rows):
        # Verify the pinned omissions after all hooks have been released. Never
        # skip a reversal just because an omitted reader changed mid-session.
        self.check_exclusions()
        for label, b in session.branches.items():
            entry = rows[label]
            require(b.key is b.live is None and entry['scope'] == b.target.scope.ticket
                    and entry['bytes_verified'] is entry['restored'] is entry['idle_audit'] is True
                    and all(entry[key] == 0 for key in ('leases', 'bindings', 'owners', 'hooks')),
                    'COMBINED_AUDIT')
        return dict(restored=True, bytes_verified=True, idle_audit=True,
                    leases=0, bindings=0, owners=0, hooks=0, branches=rows)

    def finish(self, session, rows):
        result = self.audit(session, rows)
        require(all(isinstance(item.get('final'), dict)
                    and type(item['final'].get('idle')) is bool
                    and type(item['final'].get('pins')) is int and item['final']['pins'] >= 0
                    for item in rows.values()), 'COMBINED_LAST_READ')
        return result


def temporary_plan(sources, inventory):
    """Validate this adapter family before passing the physical plan to the lifecycle."""
    qsa=sources.get('qsa')
    expert=sources.get('expert')
    from dcatpfi_tools.service_ep_stack_call import ColumnLayerSession
    from dcatpfi_tools.service_ep_temporary import LayerSession

    from .service_combined_scope import physical_branches, temporary_contract, pinned_axis
    from .service_qsa_replicas import Inventory
    require((expert is not None or qsa is not None)
            and (expert is None or type(expert) is GroupedBinding and expert.adapter in (LayerSession,ColumnLayerSession))
            and (qsa is None or type(qsa) is ProducerBinding and qsa.adapter is Session),
            'COMBINED_ADAPTER')
    q=qsa.target.inventory if qsa is not None else inventory
    require(type(q) is Inventory,'COMBINED_LINEAR_INVENTORY')
    runner=q.runner
    name=(expert if expert is not None else qsa).target.scope.name
    candidates = physical_branches(q.cache, sources, **pinned_axis(q,name))
    roles = tuple(item.label for item in candidates)
    branches = {item.label: item.binding for item in candidates}
    spec=CONTRACTS[name]
    operation=temporary_contract(name)
    require(not spec.persistent and len({b.target.scope.ticket for b in branches.values()})==len(branches),
            'COMBINED_SCOPE')
    paths={}
    if expert is not None:
        dispatch=expert.target.facts['dispatch']
        require(dispatch['unit']==operation['unit'] and dispatch['variant']==spec.version
                and dispatch['mode']==spec.mode and dispatch['layer_axis']=='ep_stack.1'
                and dispatch['recovery']=='temporary_packet' and expert.target.inventory.placement is not None,
                'COMBINED_SCOPE')
        paths['expert']=tuple(dispatch['paths'])
    else:
        require(operation['unit']=='adjacent_scale','COMBINED_SCOPE')
        q.check_entry(qsa.target.scope,install=True)
    require(all(q.cache is b.target.inventory.cache and q.identity==b.target.inventory.identity
                and q.epoch==b.target.inventory.epoch==q.identity['boot']
                and b.target.scope.name==name and b.owns_target(runner)
                and b.ops is q.ops and b.live is b.key is None
                and b.target.scope.ticket==b.target.facts['ticket'] for b in branches.values()),
            'COMBINED_IDENTITY')
    if qsa is not None:
        paths['qsa']=tuple(dict.fromkeys(path for entry in qsa.target.facts['dispatch']['readers']
                                         for path in (entry['qkv'],entry['index'])))
    require(all({('dispatch', p) for p in paths[item.label]} == set(item.writers)
                and len(paths[item.label]) == len(item.writers) for item in candidates),
            'COMBINED_WRITER_DRIFT')
    policy=TemporaryProjection(branches,roles,q)
    return CompositePlan.resolve(name,q.identity,candidates,policy),runner


class CombinedSession(CompositeSession):
    def __init__(self, plan, runner, *, inventory=None):
        if not isinstance(plan,CompositePlan):
            # Old direct callers pass a pair. Product callers always pass a resolved plan.
            sources={'expert':runner}
            if plan is not None:
                sources['qsa']=plan
            plan,runner=temporary_plan(sources,inventory)
        super().__init__(plan,runner)

    @staticmethod
    def _envelope(sample):
        reports = sample['branches'].values()
        return dict(sample, idle=all(r['idle'] for r in reports),
                    pins=sum(r['pins'] for r in reports))

    def status(self):
        self.plan.policy.check_exclusions(self)
        return super().status()

    def worker_status(self):
        return self._envelope(self.status())

    def worker_step(self, stage, stamp, name, *, operation):
        """Return a single copy of the last pre-detach reports on the wire."""
        original = self._activation
        if stamp['action']=='disable':
            # A local rollback may predate attach. A clean must never invent
            # an activation from its own operation or from a stale binding.
            require(original is not None and original[:2] == (self.key, 'enable')
                    and self.live is self and self.matches(), 'COMBINED_ACTIVATION')
        row = self.step(stage, stamp, name, operation=operation)
        if stage == 'rolled_back' or (stage == 'applied' and stamp['action']=='disable'):
            key = [stamp['service'], stamp['owner'], stamp['generation'], name]
            last = {k: value['final'] for k, value in row['branches'].items()}
            row['branches'] = {k: {field:v for field,v in value.items() if field!='final'}
                               for k, value in row['branches'].items()}
            row['final'] = self._envelope(dict(rank=self.plan.rank, boot=self.plan.boot,
                    key=key, operation=original[2] if original is not None else operation, branches=last))
            self.recovery = row['branches']
        return row
