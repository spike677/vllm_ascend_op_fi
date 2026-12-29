"""One generation of an installed service, independent of model and operator.

Plans contain live references and cannot be deserialized as write permits.
Ownership keys identify actual write regions or hook slots. Only an identical
writer can share them. A branch retains every declared consumer of that write.
"""
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import MappingProxyType

from .service_projection_events import require


@dataclass(frozen=True)
class BranchSpec:
    label: str
    binding: object
    writers: tuple
    readers: tuple
    executions: object = None


@dataclass(frozen=True)
class ServicePlan:
    """Immutable activation scope, compiled from bindings before any Worker votes."""
    name: str
    version: str
    policy: str
    service: str
    members: tuple
    roles: tuple
    targets: tuple

    @classmethod
    def bind(cls, name, version, policy, owners, roles, targets):
        members = tuple(zip(owners.members, owners.boots, strict=True))
        roles, targets = tuple(roles), tuple(targets)
        require(name and version and policy and owners.service and members
                and all(type(r) is int and r >= 0 and type(b) is str and b for r, b in members)
                and len({r for r, _ in members}) == len({b for _, b in members}) == len(members)
                and roles and len(roles) == len(set(roles)) and all(roles)
                and len(targets) == len(members) and all(type(t) is str and t for t in targets), 'COMPOSITE_SERVICE_PLAN')
        return cls(name, version, policy, owners.service, members, roles, targets)

    def check(self, rows, reason):
        require(len(rows) == len(self.members) and all(
            type(row) is dict and type(row.get('rank')) is int and row['rank'] == rank and row.get('boot') == boot
            and type(row.get('branches')) is dict and row['branches'].keys() == set(self.roles)
            for row, (rank, boot) in zip(rows, self.members, strict=True)), reason)


@dataclass(frozen=True)
class CompositePlan:
    name: str
    service: str
    rank: int
    boot: str
    branches: tuple
    policy: object

    @classmethod
    def resolve(cls, name, identity, candidates, policy):
        registered, claimed = {}, {}
        for spec in candidates:
            require(isinstance(spec, BranchSpec) and spec.label and spec.writers and spec.readers
                    and len(spec.writers) == len(set(spec.writers)), 'COMPOSITE_INCOMPLETE')
            if spec.executions is not None:
                from .bindings.branches import BranchSet
                require(type(spec.executions) is BranchSet
                        and spec.executions.role is spec.binding.role
                        and spec.executions.role.key == spec.label
                        and {spec.executions.reader, *(p.writer for p in spec.executions.paths)}
                        <= {slot[1] for slot in spec.writers}, 'COMPOSITE_BRANCH_SET')
            if spec.label in registered:
                old = registered[spec.label]
                require(old.binding is spec.binding and old.writers == spec.writers
                        and old.executions == spec.executions, 'COMPOSITE_ALIAS')
                readers = tuple(dict.fromkeys(old.readers + spec.readers))
                registered[spec.label] = replace(old, readers=readers)
                continue
            for slot in spec.writers:
                require(slot not in claimed, 'COMPOSITE_ALIAS')
                claimed[slot] = spec.label
            registered[spec.label] = spec
        require(registered and name and identity['boot'] and identity['replica']['run']
                and type(identity['rank']) is int and identity['rank'] >= 0
                and policy.method, 'COMPOSITE_UNBOUND')
        expected = getattr(policy, 'roles', None)
        require(expected is None or tuple(registered) == expected, 'COMPOSITE_PLAN_ROLES')
        return cls(name, identity['replica']['run'], identity['rank'], identity['boot'],
                   tuple(registered.values()), policy)


class CompositeSession:
    """One local transaction. Only the all-member coordinator can release traffic."""

    def __init__(self, plan, runner):
        self.plan, self.runner = plan, runner
        self.name, self.service = plan.name, plan.service
        self.branches = MappingProxyType({b.label: b.binding for b in plan.branches})
        self.generation = max(b.generation for b in self.branches.values())
        self.key = self.live = self._prepared = self._activation = self._compensated = None
        self.isolated = False
        self.recovery = {}

    def check_branches(self, rows):
        require(rows.keys() == self.branches.keys(), 'COMPOSITE_PLAN_BRANCHES')
        return rows

    def owns_target(self, runner):
        return runner is self.runner and all(b.owns_target(runner) for b in self.branches.values())

    def transfer_idle(self, successor, generation):
        """Carry the generation floor to another binding on the same live Worker."""
        require(self.key is self.live is self._activation is self._prepared is self._compensated is None
                and not self.isolated and self.service == successor.service
                and self.runner is successor.runner and self.plan.boot == successor.plan.boot
                and self.plan.rank == successor.plan.rank and type(generation) is int
                and generation > max(self.generation, successor.generation), 'COMPOSITE_HANDOFF')
        self.audit()
        successor._check_entry()
        successor.generation = max(self.generation, successor.generation)

    def _check_entry(self):
        require(self.owns_target(self.runner), 'COMBINED_ENTRY_DRIFT')
        self.plan.policy.check_entry(self)

    def matches(self):
        return bool(self.key is not None and not self.isolated and self.owns_target(self.runner)
                    and all(b.key == self.key and b.matches() for b in self.branches.values())
                    and self.plan.policy.live(self))

    def snapshot(self):
        return self.check_branches({label: b.snapshot() for label, b in self.branches.items()})

    def status(self):
        require(self.matches() and self._activation is not None and self.live is self,
                'COMBINED_NOT_BOUND')
        return dict(rank=self.plan.rank, boot=self.plan.boot, key=list(self.key),
                    operation=self._activation[2], branches=self.snapshot())

    def audit(self):
        require(self.key is self.live is None and not self.isolated, 'COMBINED_NOT_IDLE')
        try:
            require(self.owns_target(self.runner), 'COMBINED_TARGET')
            rows = self.check_branches({k: b.audit() for k, b in self.branches.items()})
            result = self.plan.policy.audit(self, rows)
        except BaseException:
            self.isolated = True
            raise
        self._prepared = None
        return result

    def _release(self, stage, stamp):
        # Every prepared adapter receives the reversal, including an adapter
        # which raised after a partial install. Preserve the earliest error.
        self.recovery = {}
        failure = None
        for label, b in reversed(self.branches.items()):
            try:
                self.recovery[label] = b.step(stage, stamp, self.name)
            except BaseException as exc:
                self.recovery[label] = dict(error=type(exc).__name__, reason=str(exc)[:160])
                if failure is None:
                    failure = exc
        try:
            if failure is not None:
                raise failure
            result = self.plan.policy.finish(self, self.check_branches(self.recovery))
        except BaseException:
            self.isolated = True
            raise
        self.key = self.live = self._activation = self._prepared = None
        # A terminal policy can stop all branches without restoring them.
        # Never let such a session re-arm or pass an idle audit.
        if result.get('isolation_required') or result.get('release_allowed') is False:
            self.isolated = True
        return result

    def step(self, stage, stamp, name, *, operation=None):
        """Coordinate all installed bindings with the same controller operation.

        A rejected local attach compensates immediately. An outer rollback
        then returns that proof once, without detaching the same hooks twice.
        """
        action = stamp['action']
        key = (stamp['service'], stamp['owner'], stamp['generation'], name)
        require(name == self.name and key[0] == self.service and key[1]
                and type(key[2]) is int and key[2] > 0 and action in ('enable', 'disable')
                and type(operation) is str and operation and not self.isolated, 'COMBINED_OWNER')
        transition = getattr(self.plan.policy, 'transition', None)
        if transition is not None:
            transition(self, key, action, operation)
        token = (key, action, operation)
        enable = action == 'enable'
        if stage == 'drained':
            require(self._prepared is self._compensated is None and self.owns_target(self.runner), 'COMBINED_BUSY')
            if enable:
                require(self.key is None and key[2] > self.generation, 'COMBINED_STALE')
                self._check_entry()
                self.recovery = {}
            else:
                require(self.key == key and self.matches(), 'COMBINED_BINDING')
            rows = {label: b.step(stage, stamp, name) for label, b in self.branches.items()}
            self._prepared = token
            return dict(ready=True, branches=self.check_branches(rows))

        if stage == 'rolled_back':
            require(enable, 'COMBINED_ROLLBACK')
            if self._compensated == token:
                self.audit()
                self._compensated = None
                return self.plan.policy.finish(self, self.check_branches(self.recovery))
            require((self._prepared is None and token == self._activation)
                    or (self.key is None and token == self._prepared),
                    'COMBINED_ROLLBACK')
            return self._release(stage, stamp)

        require(stage == 'applied' and token == self._prepared, 'COMBINED_OPERATION')
        if not enable:
            return self._release(stage, stamp)
        self._check_entry()
        self.generation, self.key, self._activation = key[2], key, token
        self._prepared = None
        try:
            install_context = getattr(self.plan.policy, 'install_context', None)
            rows = {}
            for label, b in self.branches.items():
                with install_context(self, label, key) if install_context is not None else nullcontext():
                    rows[label] = b.step(stage, stamp, name)
            self.plan.policy.installed(self, key, operation)
            require(self.matches(), 'COMBINED_INSTALL')
        except BaseException as first:
            try:
                self._release('rolled_back', stamp)
            except BaseException as recovery:
                # Keep the install failure as the top-level diagnostic.
                raise first from recovery
            if not self.isolated:
                self._compensated = token
            raise
        self.live = self
        return dict(binding_verified=True, armed=True, branches=self.check_branches(rows))
