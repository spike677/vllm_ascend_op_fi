"""Reviewed execution alternatives for a single semantic role.

The plan owns the physical hooks. Only a completed reader may credit a
specific path. No probe executes a second copy of the model operation.
"""
from dataclasses import dataclass

from ..service_catalogue import MAIN_CACHE, ROLES
from .interfaces import check


@dataclass(frozen=True)
class Execution:
    key: str
    owner: str
    writer: str
    handler: str
    boundary: str = 'python'


@dataclass(frozen=True)
class BranchSet:
    role: object
    paths: tuple[Execution, ...]
    reader_owner: str
    reader: str

    def __post_init__(self):
        check(any(self.role is role for role in ROLES) and type(self.paths) is tuple
              and self.paths and self.reader_owner.isidentifier() and self.reader.isidentifier(),
              'BRANCH_SET')
        keys, slots = set(), set()
        for path in self.paths:
            check(isinstance(path, Execution) and path.boundary in ('python', 'torch')
                  and all(field.isidentifier() for field in
                          (path.key, path.owner, path.writer, path.handler))
                  and path.key not in keys and (path.owner, path.writer) not in slots
                  and (path.owner, path.writer) != (self.reader_owner, self.reader),
                  'BRANCH_SET_PATH')
            keys.add(path.key)
            slots.add((path.owner, path.writer))

    @property
    def names(self):
        return tuple(p.key for p in self.paths)

    def select(self, key):
        for path in self.paths:
            if path.key == key:
                return path
        if key is None:
            raise ValueError('FUSED_SOURCE_UNEXPOSED:' + self.role.key)
        raise ValueError('BRANCH_UNREVIEWED:' + self.role.key)

    def sites(self, points):
        """Enumerate the union exactly once, including shared module functions."""
        seen = set()
        for point in points:
            for path in self.paths:
                owner = getattr(point, path.owner)
                slot = (id(owner), path.writer)
                if slot not in seen:
                    check(callable(getattr(owner, path.writer, None)), 'BRANCH_CALLABLE:' + path.writer)
                    seen.add(slot)
                    yield owner, path.writer, path.handler
            reader = getattr(point, self.reader_owner)
            slot = (id(reader), self.reader)
            if slot not in seen:
                check(callable(getattr(reader, self.reader, None)), 'BRANCH_CALLABLE:' + self.reader)
                seen.add(slot)
                yield reader, self.reader, 'read'

    def receipt(self, consumed):
        check(set(consumed) <= set(self.names) and
              all(type(n) is int and n >= 0 for n in consumed.values()), 'BRANCH_ACCOUNTING')
        return dict(role=self.role.key, admitted=list(self.names), reader=self.reader,
                    consumed={key: consumed.get(key, 0) for key in self.names})


QSA_BRANCHES = BranchSet(MAIN_CACHE, (
    Execution('independent', 'impl', 'do_kv_cache_update', 'independent'),
    Execution('lightning_v2', 'li', 'pack_qsa_group_indices_npu', 'packed'),
), 'gbsa', 'generic_block_sparse_attention')
