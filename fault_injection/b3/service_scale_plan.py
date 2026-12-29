"""Two persistent operand domains under one terminal recovery policy.

The existing all-member owner ballot gates the physical expert write. The
linear proposals must *also* have passed before that ballot may execute.
The same permission binds both storage scopes and the restart requirement.
The policy cannot create a grant, restart a service or release traffic.
"""
from dataclasses import replace

from .environment import fingerprint
from .service_composite import BranchSpec, CompositePlan, ServicePlan
from .service_persistent_spec import persistent_spec
from .service_projection_events import require
from .service_scale_restart import LinearScaleRestart, verify_group, restart_policy


PERSISTENT_ROLES = ('linear', 'expert')


def grant_scope(*, owners, identities, rows, census, policy):
    """Describe exactly one all-member, two-domain target. Never issue a permit."""
    from .service_combined_scales import preflight
    require(type(policy) is str and policy == restart_policy(), 'SCALE_RESTART_POLICY')
    require(rows, 'SCALE_RESTART_MEMBERS')
    spec = persistent_spec(rows[0]['name'])
    scope = preflight(rows, owners, identities, spec.name, census=census, policy=policy)
    plan = ServicePlan.bind(spec.name, scope['version'], policy, owners, PERSISTENT_ROLES,
                            [row['binding'] for row in rows])
    binding = fingerprint(dict(name=plan.name, service=plan.service, roles=plan.roles,
                               members=plan.members, targets=plan.targets, variant=spec.describe(),
                               binding=scope['binding'], manifest=scope['manifest'],
                               policy=policy, version=scope['version']))
    site = {'weight_scale': 'scale.linear+routed.1', 'weight': 'code.linear+routed.1'}[spec.mode]
    return dict(site=site, boots={str(i): b for i,b in
                zip(owners.members, owners.boots, strict=True)}, witnesses={
                str(row['rank']): fingerprint(dict(group=binding, local=row['binding'],
                    linear=row['qsa']['witness'], expert=row['sites'][spec.routed_name]['witness']))
                for row in rows})


class _ScaleBinding:
    generation = 0
    key = None

    def __init__(self, policy):
        self.policy = policy

    def owns_target(self, runner):
        p = self.policy
        return (runner is p.linear.linear.runner is p.resident.args[1]
                and p.linear.linear.cache is p.resident.inventory.cache
                and p.linear.linear.cache.model is runner.model
                and p.linear.linear.identity['boot'] == p.linear.receipt['boot']
                and p.linear.linear.identity['rank'] == p.linear.receipt['rank'])

    def audit(self):
        raise ValueError('SCALE_RESTART_REPLACEMENT_REQUIRED')

    def step(self, stage, stamp, name):
        p = self.policy
        if stage == 'rolled_back':
            raise ValueError('SCALE_RESTART_ISOLATE')
        require(name == p.spec.name and stamp == p.stamp(), 'SCALE_RESTART_OWNER')
        if stage == 'drained':
            return self.prepare() if p.stop_op is None else self.snapshot()
        require(stage == 'applied', 'SCALE_RESTART_TRANSITION')
        if p.stop_op is None:
            result = self.install()
            self.key = p.key
        else:
            result = self.stop()
            self.key = None
        return result


class _Linear(_ScaleBinding):
    def prepare(self):
        p = self.policy
        return p.linear.prepare(key=p.key, operation=p.op)

    def install(self):
        p = self.policy
        p.check_grant(p.resident, p.ctx, p.spec.routed_name, p.op, p.grant)
        return p.linear.install(p.proposals, routed=p.routed, joint=p, **p.group)

    def matches(self):
        return self.policy.linear.phase == 'applied'

    def snapshot(self):
        p = self.policy
        report = p.linear.status()
        if p.reader is not None:
            report['reader'] = p.reader.report()
        return report

    def stop(self):
        p = self.policy
        return p.linear.stop(key=p.key, operation=p.stop_op, routed_stop=p.routed_stop)


class _Experts(_ScaleBinding):
    def prepare(self):
        p = self.policy
        return p.resident.enable('proposal', p.ctx, p.spec.routed_name, p.op, p.grant, joint=p)

    def install(self):
        p = self.policy
        return p.resident.enable('attached', p.ctx, p.spec.routed_name, p.op, dict(p.grant, readbacks=p.routed), joint=p)

    def matches(self):
        r = self.policy.resident
        return r.phase == 'attached' and r.binding == list(self.policy.spec.routed_key(self.policy.key))

    def snapshot(self):
        return self.policy.resident.status()[1]

    def stop(self):
        p = self.policy
        # Preserve the original EP ballot while verifying the linear operands.
        # An unproven detach leaves the session isolated.
        p.stop_reading()
        p.routed_stop = p.resident.stop(replace(p.ctx, action='disable'), p.spec.routed_name, p.stop_op)
        return p.routed_stop


class RestartScales:
    """An explicit per-generation binding, not a fallback from local snapshots."""

    roles = PERSISTENT_ROLES

    def __init__(self, linear, ctx, operation, grant, group, *, observe_cpu=False):
        require(type(linear) is LinearScaleRestart and linear.phase == 'new'
                and ctx.action == 'enable' and ctx.invalidate and not ctx.external
                and ctx.ranks == group['owners'].members and ctx.service == group['owners'].service,
                'SCALE_RESTART_CONTEXT')
        self.method = restart_policy()
        self.linear, self.resident, self.group = linear, linear.resident, group
        self.ctx, self.op, self.grant = ctx, operation, grant
        self.spec = persistent_spec(linear.receipt['name'])
        self.key = ctx.service, ctx.owner, ctx.generation, self.spec.name
        self.proposals = self.routed = self.stop_op = self.routed_stop = None
        require(type(observe_cpu) is bool, 'SCALE_RESTART_READER_MODE')
        self.observe_cpu = observe_cpu
        self.reader = self.reader_stop = None
        self.scope = grant_scope(**group, policy=self.method)
        self.seal = fingerprint((self.scope, grant))
        self.check_grant(self.resident, ctx, self.spec.routed_name, operation, grant)

    def check_grant(self, resident, ctx, name, operation, data):
        """Revalidate the installed file at each vote and before either domain writes."""
        from .service_admission import permit
        i = self.group['owners'].members.index(resident.rank)
        expected = self.scope
        require(self.resident is resident and ctx == self.ctx and name == self.spec.routed_name
                and operation == self.op and self.seal == fingerprint((expected, self.grant))
                and self.linear.receipt == self.group['rows'][i]
                and resident.records[name] == self.linear.receipt['sites'][name]
                and all(data.get(k) == self.grant.get(k) == v for k,v in expected.items())
                and data.get('permit') == self.grant.get('permit')
                and permit(self.spec.name, expected['witnesses'][str(resident.rank)], resident.rank,
                           ctx.ranks, expected['boots']) == data['permit'], 'SCALE_RESTART_GRANT')

    def plan(self):
        row, q = self.linear.receipt, self.linear.linear
        fields = tuple(row['fields'])
        readers = tuple(r[key] for r in row['qsa']['dispatch']['readers'] for key in ('qkv', 'index'))
        paths = tuple(row['sites'][self.spec.routed_name]['dispatch']['paths'])
        specs = (BranchSpec('linear', _Linear(self), fields, readers),
                 BranchSpec('expert', _Experts(self), tuple((p, w) for p in paths for w in ('w13','w2')), paths))
        return CompositePlan.resolve(self.spec.name, q.identity, specs, self)

    def stamp(self):
        return (self.ctx if self.stop_op is None else replace(self.ctx, action='disable')).stamp()

    def vote(self, proposals, review):
        """No local or routed writes before the last W8 proposal is verified."""
        w = self.linear
        require(w.phase == 'prepared' and self.proposals is None, 'SCALE_RESTART_VOTE')
        verify_group(proposals, key=self.key, operation=self.op, **self.group)
        i = self.group['owners'].members.index(w.receipt['rank'])
        require(fingerprint(proposals[i]) == w.ready, 'SCALE_RESTART_PROPOSAL')
        self.proposals = proposals
        self.proposal_digest = fingerprint(proposals)
        return self.resident.enable('prepared', self.ctx, self.spec.routed_name, self.op, dict(self.grant, review=review), joint=self)

    def commit_owner(self, votes):
        """Existing verified owner ballot. A partial write requires isolation."""
        require(self.proposals is not None and fingerprint(self.proposals) == self.proposal_digest
                and self.linear._read(propose=True) == self.linear.proposal, 'SCALE_RESTART_DRIFT')
        return self.resident.enable('applied', self.ctx, self.spec.routed_name, self.op, dict(self.grant, votes=votes), joint=self)

    def accept(self, routed):
        require(self.resident.phase == 'applied' and self.routed is None, 'SCALE_RESTART_READBACK')
        self.linear._check_routed(routed)
        self.routed = routed

    def transition(self, session, key, action, operation):
        require(key == self.key and action == self.stamp()['action']
                and operation == (self.stop_op or self.op), 'SCALE_RESTART_TRANSITION')

    def check_entry(self, session):
        p, r = self.linear.phase, self.resident.phase
        require((p == 'new' and r == 'idle') or
                (p == 'prepared' and r == 'applied' and self.routed is not None
                 and fingerprint(self.proposals) == self.proposal_digest), 'SCALE_RESTART_STAGE')

    def needs_reader(self):
        # Offline write-only fixtures have no scheduler. A device can never opt out.
        return self.linear.device.type != 'cpu' or self.observe_cpu

    def installed(self, session, key, operation):
        require(key == self.key and operation == self.op and self.linear.phase == 'applied'
                and self.resident.phase == 'attached' and self.reader is None, 'SCALE_RESTART_INSTALL')
        if self.needs_reader():
            from .service_scale_reader import make_scale_session
            self.reader = make_scale_session(self.linear, key=key, operation=operation)
            try:
                self.reader.attach()
                require(self.live(session), 'SCALE_RESTART_READER')
            except BaseException as first:
                try:
                    self.reader.detach()
                except BaseException as removal:
                    raise first from removal
                raise

    def live(self, session):
        return (self.linear.phase == 'applied' and self.resident.phase == 'attached'
                and (not self.needs_reader() or self.reader is not None
                     and bool(self.reader.pins) and self.reader_stop is None))

    def stop_reading(self):
        if self.needs_reader():
            require(self.reader is not None and self.reader_stop is None, 'SCALE_RESTART_READER')
            self.reader.detach()
            result = self.reader.verify_detached()
            require(result['detached_verified'] is True and result['key'] == list(self.key)
                    and result['operation'] == self.op and result['rank'] == self.resident.rank
                    and not result['open_step'] and not result['recovery_proven'],
                    'SCALE_RESTART_READER_STOP')
            self.reader_stop = result

    def stopping(self, ctx, operation):
        require(self.stop_op is None and ctx == replace(self.ctx, action='disable')
                and type(operation) is str and operation and operation != self.op,
                'SCALE_RESTART_STOP')
        self.stop_op = operation

    def finish(self, session, rows):
        require(rows['expert'] == self.routed_stop and rows['linear']['stop_verified']
                and rows['linear']['stop_operation'] == self.stop_op, 'SCALE_RESTART_STOP')
        require(not self.needs_reader() or self.reader_stop is not None and not self.reader.pins,
                'SCALE_RESTART_READER_STOP')
        return dict(branches=rows, stopped=True, restored=False, recovery_proven=False,
                    **({'linear_reader': self.reader_stop} if self.reader_stop is not None else {}),
                    restart_required=True, isolation_required=True, release_allowed=False,
                    restart_authorized=False, counts_as_online_clean=False)
