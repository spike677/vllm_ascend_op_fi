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


from .service_composite import BranchSpec, CompositePlan, CompositeSession


class TemporaryProjection:
    def __init__(self, branches):
        from .service_combined_scope import TEMPORARY_ROLES, temporary_contract
        self.roles = TEMPORARY_ROLES
        names = {b.target.scope.name for b in branches.values()}
        require(len(names) == 1, 'COMBINED_SCOPE')
        self.method = temporary_contract(names.pop())['recovery']
        self._bound = tuple((b.target, b.adapter) for b in branches.values())

    def check_entry(self, session):
        inv = session.branches['qsa'].target.inventory
        require(session.runner.execute_model == inv.execute and session.runner.prepare_inputs == inv.prepare
                and all(b.target is target and b.adapter is adapter and b.ops is inv.ops
                        and b.target.inventory.cache is inv.cache and b.key is b.live is None
                        for b, (target, adapter) in zip(session.branches.values(), self._bound, strict=True)),
                'COMBINED_ENTRY_DRIFT')

    def install_context(self, session, label, key):
        from contextlib import nullcontext
        from .service_ep_capability import paired_activation
        if label == 'expert':
            return paired_activation(session.branches['qsa'], session.branches['expert'], key)
        return nullcontext()

    def installed(self, session, key, operation):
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


class CombinedSession(CompositeSession):
    def __init__(self, qsa, expert):
        from dcatpfi_tools.service_ep_stack_call import ColumnLayerSession
        from dcatpfi_tools.service_ep_temporary import LayerSession

        require(type(qsa) is ProducerBinding and type(expert) is GroupedBinding
                and qsa.adapter is Session and expert.adapter in (LayerSession, ColumnLayerSession),
                'COMBINED_ADAPTER')
        branches = dict(qsa=qsa, expert=expert)
        runner = qsa.runner
        name = qsa.target.scope.name
        spec = CONTRACTS[name]
        q, e = (b.target.inventory for b in branches.values())
        dispatch = expert.target.facts['dispatch']
        from .service_combined_scope import temporary_contract
        operation = temporary_contract(name)
        require(name == expert.target.scope.name and not spec.persistent
                and dispatch['unit'] == operation['unit'] and dispatch['variant'] == spec.version
                and dispatch['mode'] == spec.mode and dispatch['layer_axis'] == 'ep_stack.1'
                and dispatch['recovery'] == 'temporary_packet' and e.placement is not None
                and qsa.target.scope.ticket != expert.target.scope.ticket, 'COMBINED_SCOPE')
        require(q.cache is e.cache and q.ops is e.ops is qsa.ops is expert.ops
                and q.identity == e.identity and q.epoch == e.epoch == q.identity['boot']
                and all(b.owns_target(runner) for b in branches.values()) and all(
                    b.live is b.key is None and b.target.scope.ticket == b.target.facts['ticket']
                    for b in branches.values()), 'COMBINED_IDENTITY')
        # A shared quantizer has one producer and two distinct downstream
        # edges. The expert adapter owns one group of hooks per layer.
        qpaths = tuple(path for entry in qsa.target.facts['dispatch']['readers']
                       for path in (entry['qkv'], entry['index']))
        epaths = tuple(dispatch['paths'])
        candidates = (BranchSpec('qsa', qsa, tuple(('dispatch', path) for path in qpaths), qpaths),
                      BranchSpec('expert', expert, tuple(('dispatch', path) for path in epaths), epaths))
        super().__init__(CompositePlan.resolve(name, q.identity, candidates, TemporaryProjection(branches)),
                         runner)

    @staticmethod
    def _envelope(sample):
        reports = sample['branches'].values()
        return dict(sample, idle=all(r['idle'] for r in reports),
                    pins=sum(r['pins'] for r in reports))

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
