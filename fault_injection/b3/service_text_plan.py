"""Worker-local plan for an already selected, temporary Q-norm output.

No discovery, permission or controller registration here. The dedicated
coordinator still owns all-member checks, draining and cache invalidation.
"""
from dataclasses import dataclass

from .service_catalogue import NORM, TEXT_CONTRACTS
from .service_composite import BranchSpec, CompositePlan, CompositeSession
from .service_projection_events import require
from .service_text import JOINT
from .service_text_replica import Inventory, ReplicaText
from .service_worker import Binding


def _selection(name, binding):
    spec = TEXT_CONTRACTS.get(name)
    require(spec is not None and spec.role == NORM and spec.mode == 'norm_output'
            and not spec.persistent and type(binding) is Binding and binding.role == spec.role
            and type(binding.ops) is Inventory and binding.adapter is ReplicaText and not binding.measure,
            'TEXT_PLAN_SCOPE')
    inv = binding.ops
    facts, target = inv.target(name)
    require(binding.runner is inv.runner and binding.target is target and binding.site == facts['site']
            and binding.key is binding.live is None and binding.before == facts['replica']
            and facts['dispatch']['consumer'] == spec.role.reader(inv.identity['profile']),
            'TEXT_PLAN_TARGET')
    return facts


@dataclass(frozen=True)
class _TextPolicy:
    inventory: Inventory
    witness: str
    method = 'release_private'

    def check_entry(self, session):
        binding = session.branches[NORM.key]
        require(binding.ops is self.inventory and binding.runner is session.runner
                and self.witness == _selection(session.name, binding)['witness'],
                'TEXT_PLAN_DRIFT')

    def installed(self, session, key, operation):
        binding = session.branches[NORM.key]
        require(binding.key == key and binding.live.spec is TEXT_CONTRACTS[session.name]
                and {(id(obj), name) for obj, name, *_ in binding.live.pins}
                == set(session.plan.branches[0].writers), 'TEXT_PLAN_HOOKS')

    def live(self, session):
        active = session.branches[NORM.key].live
        identity = self.inventory.identity
        return (active.ops is self.inventory and identity['boot'] == session.plan.boot
                and identity['rank'] == session.plan.rank and identity['replica']['run'] == session.service
                and active.thread is active.frame is active.pending is active.axis is None
                and not active.inside)

    def audit(self, session, rows):
        # Binding.audit already verifies original bytes. Also require all
        # methods to be back on the registered objects before reporting idle.
        self.check_entry(session)
        result = rows[NORM.key]
        require(result['idle_audit'] is result['restored'] is result['bytes_verified'] is True
                and result['operands'] == session.branches[NORM.key].before
                and all(result[k] == 0 for k in ('hooks', 'leases', 'bindings', 'owners')),
                'TEXT_PLAN_RESTORE')
        return result

    finish = audit


def text_plan(name, binding):
    """Bind one reviewed path. A plan is not a grant or proof of a read."""
    facts = _selection(name, binding)
    inv = binding.ops
    hooks = ((id(inv.runner), 'execute_model'), (id(inv.runner), 'prepare_inputs'),
             (id(inv.owner), '_main_fused_norm_rope_eligible'), (id(inv.owner), '_project_qkv_gate'),
             (id(binding.target), 'forward'), (id(inv.owner.rotary_emb), 'forward'))
    if facts['dispatch']['projection']['joint']:
        hooks += ((id(inv.owner), JOINT),)
    branch = BranchSpec(binding.role.key, binding, hooks, (facts['dispatch']['consumer'],))
    return CompositePlan.resolve(name, inv.identity, (branch,), _TextPolicy(inv, facts['witness']))


class TextSession(CompositeSession):
    """One selected Q-norm binding with the existing dedicated Worker wire format."""

    @property
    def binding(self):
        return self.branches[NORM.key]

    @classmethod
    def select(cls, name, binding):
        """Called only after idle audit. Variance modes share the original generation floor."""
        if isinstance(binding, cls):
            if binding.name == name:
                return binding
            binding = binding.binding
        if TEXT_CONTRACTS[name].mode != 'norm_output':
            return binding
        return cls(text_plan(name, binding), binding.runner)

    def worker_status(self):
        if self.live is None:
            self.audit()
            return self.binding.snapshot()
        return self.status()['branches'][NORM.key]

    def worker_step(self, stage, stamp, name, *, operation):
        receipt = self.step(stage, stamp, name, operation=operation)
        if stage == 'drained' or (stage == 'applied' and stamp['action'] == 'enable'):
            return receipt['branches'][NORM.key]
        return receipt
