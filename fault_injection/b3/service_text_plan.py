"""Worker-local plan for temporary prepared-text operations.

No discovery, permission or controller registration here. The dedicated
coordinator still owns all-member checks, draining and cache invalidation.
"""
from dataclasses import dataclass

from .service_catalogue import NORM, ROTARY, TEXT_CONTRACTS
from .service_composite import BranchSpec, CompositePlan, CompositeSession
from .service_projection_events import require
from .service_text import JOINT
from .service_text_replica import Inventory, ReplicaText
from .service_worker import Binding


def _selection(name, binding):
    spec = TEXT_CONTRACTS.get(name)
    require(spec is not None and spec.role in (NORM, ROTARY)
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
    key: str
    method = 'release_private'

    def check_entry(self, session):
        binding = session.branches[self.key]
        require(binding.ops is self.inventory and binding.runner is session.runner
                and self.witness == _selection(session.name, binding)['witness'],
                'TEXT_PLAN_DRIFT')

    def installed(self, session, key, operation):
        binding = session.branches[self.key]
        require(binding.key == key and binding.live.spec is TEXT_CONTRACTS[session.name]
                and {(id(obj), name) for obj, name, *_ in binding.live.pins}
                == set(session.plan.branches[0].writers), 'TEXT_PLAN_HOOKS')

    def live(self, session):
        active = session.branches[self.key].live
        identity = self.inventory.identity
        return (active.ops is self.inventory and identity['boot'] == session.plan.boot
                and identity['rank'] == session.plan.rank and identity['replica']['run'] == session.service
                and active.thread is active.frame is active.pending is active.axis is None
                and active.active_index is None and not active.inside)

    def audit(self, session, rows):
        # Binding.audit already verifies original bytes. Also require all
        # methods to be back on the registered objects before reporting idle.
        self.check_entry(session)
        result = rows[self.key]
        require(result['idle_audit'] is result['restored'] is result['bytes_verified'] is True
                and result['operands'] == session.branches[self.key].before
                and all(result[k] == 0 for k in ('hooks', 'leases', 'bindings', 'owners')),
                'TEXT_PLAN_RESTORE')
        return result

    finish = audit


def text_plan(name, binding):
    """Bind one reviewed path. A plan is not a grant or proof of a read."""
    facts = _selection(name, binding)
    inv = binding.ops
    slots = [(id(inv.runner), 'execute_model'), (id(inv.runner), 'prepare_inputs')]
    for owner, module, reader, *_ in inv.points[binding.role]:
        slots.extend(((id(owner), '_main_fused_norm_rope_eligible'), (id(owner), '_project_qkv_gate')))
        if binding.role == NORM:
            slots.extend(((id(module), 'forward'), (id(reader), 'forward')))
        else:
            slots.append((id(reader), '_forward_prepared'))
        if callable(getattr(owner, JOINT, None)):
            slots.append((id(owner), JOINT))
    hooks = tuple(dict.fromkeys(slots))
    branch = BranchSpec(binding.role.key, binding, hooks, (facts['dispatch']['consumer'],))
    return CompositePlan.resolve(name, inv.identity, (branch,), _TextPolicy(inv, facts['witness'], binding.role.key))


class TextSession(CompositeSession):
    """One bound role across its declared layers with the existing dedicated Worker wire format."""

    @property
    def binding(self):
        return self.branches[TEXT_CONTRACTS[self.name].role.key]

    @classmethod
    def select(cls, name, binding):
        """Called only after idle audit. Variance modes share the original generation floor."""
        if isinstance(binding, cls):
            if binding.name == name:
                return binding
            binding = binding.binding
        return cls(text_plan(name, binding), binding.runner)

    def worker_status(self):
        if self.live is None:
            self.audit()
            return self.binding.snapshot()
        return self.status()['branches'][self.binding.role.key]

    def worker_step(self, stage, stamp, name, *, operation):
        receipt = self.step(stage, stamp, name, operation=operation)
        if stage == 'drained' or (stage == 'applied' and stamp['action'] == 'enable'):
            return receipt['branches'][self.binding.role.key]
        return receipt
