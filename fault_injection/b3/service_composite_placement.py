"""Offline placement checks for a pipeline of local composite plans.

The deployment adapter supplies the ordered Worker roster, each measured
pipeline group and the complete target assignment independently of replies.
An empty assignment still requires an acknowledgement, never an empty
CompositePlan. This module neither enables PP nor changes admission or traffic.
"""
from dataclasses import dataclass, field
from types import MappingProxyType

from .service_expert_ownership import natural, require


@dataclass(frozen=True)
class PipelineMember:
    """Global rank, Worker epoch and that Worker's ordered pipeline group."""
    rank: int
    boot: str
    pp: tuple[int, ...]

    @property
    def stage(self):
        return self.pp.index(self.rank)


@dataclass(frozen=True)
class Target:
    """One distinct deployment target with its explicit ordered physical owners."""
    key: str
    stage: int
    owners: tuple[int, ...]


@dataclass(frozen=True)
class CompositePlacement:
    key: tuple[str, str, int, str]  # service, owner, generation, mechanism
    members: tuple[PipelineMember, ...]
    targets: tuple[Target, ...]
    local: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        require(type(self.key) is tuple and len(self.key) == 4 and natural(self.key[2])
                and self.key[2] > 0 and all(type(self.key[i]) is str and self.key[i] for i in (0, 1, 3)),
                'PLACEMENT_IDENTITY')
        require(type(self.members) is tuple and self.members
                and all(type(m) is PipelineMember and natural(m.rank) and type(m.boot) is str and m.boot
                        and type(m.pp) is tuple and all(map(natural, m.pp)) and m.rank in m.pp
                        and len(set(m.pp)) == len(m.pp) for m in self.members), 'PLACEMENT_MEMBER')
        roster = {m.rank: m for m in self.members}
        require(len(roster) == len({m.boot for m in self.members}) == len(self.members)
                and len({len(m.pp) for m in self.members}) == 1
                and all(rank in roster and roster[rank].pp == m.pp for m in self.members for rank in m.pp),
                'PLACEMENT_GROUP')
        require(type(self.targets) is tuple and self.targets, 'PLACEMENT_NO_TARGETS')
        local = {rank: [] for rank in roster}
        keys = set()
        for target in self.targets:
            require(type(target) is Target and type(target.key) is str and target.key
                    and target.key not in keys and natural(target.stage)
                    and type(target.owners) is tuple and target.owners and all(map(natural, target.owners))
                    and len(set(target.owners)) == len(target.owners), 'PLACEMENT_TARGET')
            keys.add(target.key)
            for rank in target.owners:
                require(rank in roster and roster[rank].stage == target.stage, 'PLACEMENT_TARGET_OWNER')
                local[rank].append(target.key)
        object.__setattr__(self, 'local', MappingProxyType({r: tuple(v) for r, v in local.items()}))

    def review(self, receipts, *, phase, operation):
        """Check one held operation in roster order. No writes, release or recovery decision.

        Each reply supplies the measured PP members and local stage ordinal.
        Its bindings list records the actual targets before detach, independently
        of per-target hit counters. A bound but idle shard reports zero. Preserve
        owner order without summing potentially replicated TP traffic.
        """
        require(phase in ('prepare', 'stop', 'rollback') and type(operation) is str and operation,
                'PLACEMENT_PHASE')
        require(type(receipts) in (tuple, list) and len(receipts) == len(self.members),
                'PLACEMENT_MEMBER_MISSING')
        observed = {}
        for member, row in zip(self.members, receipts, strict=True):
            require(type(row) is dict and natural(row.get('rank')) and row['rank'] == member.rank
                    and row.get('boot') == member.boot and type(row.get('pp')) in (list, tuple)
                    and natural(row.get('pp_stage')) and row['pp_stage'] == member.stage
                    and all(map(natural, row['pp'])) and tuple(row['pp']) == member.pp,
                    'PLACEMENT_MEMBER_IDENTITY')
            require(type(row.get('key')) in (list, tuple) and tuple(row['key']) == self.key
                    and natural(row['key'][2]) and row.get('phase') == phase
                    and row.get('operation') == operation and row.get('ok') is True,
                    'PLACEMENT_ACK')
            expected = set(self.local[member.rank])
            bindings, hits = row.get('bindings'), row.get('hits')
            require(type(bindings) in (tuple, list) and all(type(k) is str for k in bindings),
                    'PLACEMENT_BINDINGS')
            require(expected.issubset(bindings), 'PLACEMENT_TARGET_MISSING')
            require(len(bindings) == len(expected), 'PLACEMENT_UNEXPECTED_TARGET')
            require(type(hits) is dict and hits.keys() == expected
                    and all(map(natural, hits.values())) and (phase != 'prepare' or not any(hits.values())),
                    'PLACEMENT_HITS')
            observed[member.rank] = hits
        return dict(key=self.key, phase=phase, operation=operation, members=tuple(observed),
                    control_only=tuple(rank for rank, keys in self.local.items() if not keys),
                    hits={t.key: tuple((r, observed[r][t.key]) for r in t.owners) for t in self.targets})
