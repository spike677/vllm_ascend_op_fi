"""Worker-local plan for a text operation or a cache publication and its readers.

No discovery, permission or controller registration here. The dedicated
coordinator still owns all-member checks, draining and cache invalidation.
"""
from dataclasses import dataclass

from .service_catalogue import (ALIAS, MAIN_CACHE, NORM, ROTARY, GATE, MLP, SAMPLING,
                                VOCAB, ORDER, NONFINITE, RANGE, VOCAB_NAME, DESTINATION, KEY_MASS, PATCH, TP_SUM,
                                CONTRACTS, TEXT_CONTRACTS)
from .service_composite import BranchSpec, CompositePlan, CompositeSession
from .service_projection_events import require
from .service_text import JOINT
from .service_text_replica import Inventory, ReplicaText
from .service_worker import Binding


def _selection(name, binding):
    spec = CONTRACTS.get(name)
    # Only the bounded vocabulary block has a persistent local contract.
    # Whole weight and scale sessions use a separate recovery policy.
    require(spec is not None and (not spec.persistent or name==VOCAB_NAME) and type(binding) is Binding
            and binding.role == spec.role and not binding.measure, 'TEXT_PLAN_SCOPE')
    inv = binding.ops
    if spec.role==PATCH:
        from . import service_visual_site as visual
        require(type(inv) is visual.Inventory,'TEXT_PLAN_SCOPE')
        facts,target,adapter=inv.target(name)
        require(adapter is binding.adapter and facts['dispatch']['reset']=='local_encoder_cache',
                'PATCH_PLAN_ADAPTER')
        reader=facts['dispatch']['reader']
    elif spec.role in (ALIAS, MAIN_CACHE):
        from . import service_cache_replica as cache
        require(name in cache.DECLARED and type(inv) is cache.Inventory
                and binding.adapter is cache.adapter_for(spec.role), 'TEXT_PLAN_SCOPE')
        facts, target, adapter = inv.target(name)
        require(binding.adapter is adapter, 'CACHE_PLAN_ADAPTER')
        reader = facts['dispatch']['reader']
    elif spec.role in (GATE,MLP,SAMPLING,VOCAB,ORDER,NONFINITE,RANGE,DESTINATION,KEY_MASS,TP_SUM):
        if spec.role in (VOCAB,ORDER,NONFINITE,RANGE):
            from . import service_head_replica as local
        elif spec.role==TP_SUM:
            from . import service_tp_replica as local
        elif spec.role in (DESTINATION,KEY_MASS):
            from . import service_attention_replica as local
        else:
            from . import service_local_roles as local
        require(type(inv) is local.Inventory and name in local.NAMES,'TEXT_PLAN_SCOPE')
        facts,target,adapter=inv.target(name)
        require(binding.adapter is adapter and adapter.__name__==facts['binding_method']
                and facts['semantic']==dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode),
                'LOCAL_PLAN_ADAPTER')
        reader=facts['dispatch']['consumer']
    else:
        require(name in TEXT_CONTRACTS and spec.role in (NORM, ROTARY)
                and type(inv) is Inventory and binding.adapter is ReplicaText, 'TEXT_PLAN_SCOPE')
        facts, target = inv.target(name)
        reader = facts['dispatch']['consumer']
    require(binding.runner is inv.runner and binding.target is target and binding.site == facts['site']
            and binding.key is binding.live is None and binding.before == facts['replica']
            and reader == spec.role.reader(inv.identity['profile']),
            'TEXT_PLAN_TARGET')
    return facts


@dataclass(frozen=True)
class _TextPolicy:
    inventory: object
    witness: str
    key: str
    method: str = 'release_private'

    def check_entry(self, session):
        binding = session.branches[self.key]
        require(binding.ops is self.inventory and binding.runner is session.runner
                and self.witness == _selection(session.name, binding)['witness'],
                'TEXT_PLAN_DRIFT')

    def installed(self, session, key, operation):
        binding = session.branches[self.key]
        require(binding.key == key and binding.live.spec is CONTRACTS[session.name]
                and {(id(obj), name) for obj, name, *_ in binding.live.pins}
                == set(session.plan.branches[0].writers), 'TEXT_PLAN_HOOKS')

    def live(self, session):
        active = session.branches[self.key].live
        identity = self.inventory.identity
        if active.spec.role==PATCH:
            return (active.ops is self.inventory and active.bound() and active.thread is active.pending is None
                    and active.frame is None and identity['boot']==session.plan.boot
                    and identity['rank']==session.plan.rank and identity['replica']['run']==session.service)
        if active.spec.role in (ALIAS, MAIN_CACHE):
            if (active.fresh or active.tail_lease is not None or active.positions is not None
                    or any(getattr(point, 'active', None) is not None or point.inside
                           for point in active.points)):
                return False
        elif active.spec.role in (GATE,MLP,SAMPLING,DESTINATION,KEY_MASS):
            if active.inventory is not self.inventory:
                return False
            if active.spec.role!=SAMPLING and (active.current is not None or active._rows is not None
                    or any(p.pending is not None or p.frame is not None or getattr(p,'finalize',None) is not None
                           for p in active.points)):
                return False
        elif active.spec.role==TP_SUM:
            if (active.inventory is not self.inventory or active.current is not None
                    or active.watch.active is not None or not active.watch.bound()
                    or any(p.projecting or p.linear or p.pending is not None or p.frame is not None
                           for p in active.points)):
                return False
        elif active.spec.role in (VOCAB,ORDER,NONFINITE,RANGE):
            if active._facts is not None or active._logits is not None:
                return False
        elif active.active_index is not None:
            return False
        return (active.ops is self.inventory and identity['boot'] == session.plan.boot
                and identity['rank'] == session.plan.rank and identity['replica']['run'] == session.service
                and active.thread is active.frame is active.pending is active.axis is None
                and not active.inside)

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
    if binding.role==PATCH:
        slots=inv.slots
        reader_key='reader'
    elif binding.role in (ALIAS, MAIN_CACHE):
        slots.extend(inv.writers(binding.role))
        reader_key = 'reader'
    elif binding.role in (GATE,MLP,SAMPLING,VOCAB,ORDER,NONFINITE,RANGE,DESTINATION,KEY_MASS,TP_SUM):
        slots=inv.writers[name]
        reader_key='consumer'
    else:
        slots.extend(_text_writers(binding))
        reader_key = 'consumer'
    executions = None
    if binding.role == MAIN_CACHE:
        from .bindings.branches import QSA_BRANCHES
        executions = QSA_BRANCHES
    branch = BranchSpec(binding.role.key, binding, tuple(dict.fromkeys(slots)),
                        (facts['dispatch'][reader_key],), executions)
    policy=_TextPolicy(inv, facts['witness'], binding.role.key,
                       'restore_vocab_block' if name==VOCAB_NAME else 'release_private')
    return CompositePlan.resolve(name, inv.identity, (branch,), policy)


def _text_writers(binding):
    slots = []
    for owner, module, reader, *_ in binding.ops.points[binding.role]:
        slots.extend(((id(owner), '_main_fused_norm_rope_eligible'), (id(owner), '_project_qkv_gate')))
        if binding.role == NORM:
            slots.extend(((id(module), 'forward'), (id(reader), 'forward')))
        else:
            slots.append((id(reader), '_forward_prepared'))
        if callable(getattr(owner, JOINT, None)):
            slots.append((id(owner), JOINT))
    return slots


class TextSession(CompositeSession):
    """One bound role across its declared layers with the existing dedicated Worker wire format."""

    @property
    def binding(self):
        from .service_catalogue import NATIVE_CONTRACTS
        return self.branches[NATIVE_CONTRACTS[self.name].role.key]

    @classmethod
    def select(cls, name, binding):
        """Called only after idle audit. Variance modes share the original generation floor."""
        if isinstance(binding, cls):
            if binding.name == name:
                return binding
            binding = binding.binding
        from .service_expert_binding import ROUTE_NAMES, route_plan
        plan=route_plan(name,binding) if name in ROUTE_NAMES else text_plan(name,binding)
        return cls(plan, binding.runner)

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
