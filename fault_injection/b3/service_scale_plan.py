"""Two persistent scale domains under one terminal recovery policy.

The existing all-member owner ballot gates the physical expert write. The
linear proposals must *also* have passed before that ballot may execute.
This binding has no device writer until a combined device grant and a real
linear reader are available. It cannot create a grant or release a service.
"""
from dataclasses import replace

from .environment import fingerprint
from .service_composite import BranchSpec, CompositePlan
from .service_expert_scale_write import SCALE_NAME
from .service_projection_events import require
from .service_scale_restart import LinearScaleRestart, verify_group, _policy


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
        require(name == SCALE_NAME and stamp == p.stamp(), 'SCALE_RESTART_OWNER')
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
        return p.linear.install(p.proposals, routed=p.routed, **p.group)

    def matches(self):
        return self.policy.linear.phase == 'applied'

    def snapshot(self):
        return self.policy.linear.status()

    def stop(self):
        p = self.policy
        return p.linear.stop(key=p.key, operation=p.stop_op, routed_stop=p.routed_stop)


class _Experts(_ScaleBinding):
    def prepare(self):
        p = self.policy
        return p.resident.enable('proposal', p.ctx, SCALE_NAME, p.op, p.grant)

    def install(self):
        p = self.policy
        return p.resident.enable('attached', p.ctx, SCALE_NAME, p.op, dict(p.grant, readbacks=p.routed))

    def matches(self):
        r = self.policy.resident
        return r.phase == 'attached' and r.binding == list(self.policy.key)

    def snapshot(self):
        return self.policy.resident.status()[1]

    def stop(self):
        p = self.policy
        p.routed_stop = p.resident.stop(replace(p.ctx, action='disable'), SCALE_NAME, p.stop_op)
        return p.routed_stop


class RestartScales:
    """An explicit per-generation binding, not a fallback from local snapshots."""

    def __init__(self, linear, ctx, operation, grant, group):
        require(type(linear) is LinearScaleRestart and linear.phase == 'new'
                and ctx.action == 'enable' and ctx.invalidate and not ctx.external
                and ctx.ranks == group['owners'].members and ctx.service == group['owners'].service,
                'SCALE_RESTART_CONTEXT')
        self.method = _policy()
        self.linear, self.resident, self.group = linear, linear.resident, group
        self.ctx, self.op, self.grant = ctx, operation, grant
        self.key = ctx.service, ctx.owner, ctx.generation, SCALE_NAME
        self.proposals = self.routed = self.stop_op = self.routed_stop = None

    def plan(self):
        row, q = self.linear.receipt, self.linear.linear
        fields = tuple(row['fields'])
        readers = tuple(r[key] for r in row['qsa']['dispatch']['readers'] for key in ('qkv', 'index'))
        paths = tuple(row['sites'][SCALE_NAME]['dispatch']['paths'])
        specs = (BranchSpec('linear', _Linear(self), fields, readers),
                 BranchSpec('expert', _Experts(self), tuple((p, w) for p in paths for w in ('w13','w2')), paths))
        return CompositePlan.resolve(SCALE_NAME, q.identity, specs, self)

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
        return self.resident.enable('prepared', self.ctx, SCALE_NAME, self.op, dict(self.grant, review=review))

    def commit_owner(self, votes):
        """Existing verified owner ballot. A partial write requires isolation."""
        require(self.proposals is not None and fingerprint(self.proposals) == self.proposal_digest
                and self.linear._read(propose=True) == self.linear.proposal, 'SCALE_RESTART_DRIFT')
        return self.resident.enable('applied', self.ctx, SCALE_NAME, self.op, dict(self.grant, votes=votes))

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

    def installed(self, session, key, operation):
        require(key == self.key and operation == self.op and self.live(session), 'SCALE_RESTART_INSTALL')

    def live(self, session):
        return self.linear.phase == 'applied' and self.resident.phase == 'attached'

    def stopping(self, ctx, operation):
        require(self.stop_op is None and ctx == replace(self.ctx, action='disable')
                and type(operation) is str and operation and operation != self.op,
                'SCALE_RESTART_STOP')
        self.stop_op = operation

    def finish(self, session, rows):
        require(rows['expert'] == self.routed_stop and rows['linear']['stop_verified']
                and rows['linear']['stop_operation'] == self.stop_op, 'SCALE_RESTART_STOP')
        return dict(branches=rows, stopped=True, restored=False, recovery_proven=False,
                    restart_required=True, isolation_required=True, release_allowed=False,
                    restart_authorized=False, counts_as_online_clean=False)
