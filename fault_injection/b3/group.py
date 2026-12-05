"""Actual TP group identities and B.3 applicability, without two-rank indices."""
from dataclasses import dataclass


GENERAL = frozenset(('replicated', 'row_sharded', 'column_sharded'))
TP2_ONLY = frozenset(('vocabulary', 'kv_head', 'communication', 'batch_shared'))


@dataclass(frozen=True)
class Group:
    members: tuple[int, ...]
    local_rank: int

    def __post_init__(self):
        if (not self.members or len(set(self.members)) != len(self.members) or
                any(type(x) is not int or x < 0 for x in self.members) or
                not 0 <= self.local_rank < len(self.members)):
            raise ValueError('B3_TP_GROUP_IDENTITY_INVALID')

    @property
    def rank(self):
        return self.members[self.local_rank]

    def applicability(self, kind, mode='daily'):
        if mode not in ('daily', 'acceptance') or kind not in GENERAL | TP2_ONLY:
            raise ValueError('B3_ADMISSION_CATEGORY_INVALID')
        if len(self.members) == 2:
            return dict(applicable=True, environment='TP2_CANDIDATE', qualified=False)
        if kind in GENERAL:
            return dict(applicable=True, environment='UNVERIFIED_ENVIRONMENT', qualified=False)
        return dict(applicable=False, environment='NOT_APPLICABLE', qualified=False,
                    reason='TP_NOT_VALIDATED_FOR_SHARD_OWNERSHIP')

    def checked_replies(self, replies, *, sequence, owner, binding=None):
        if len(replies) != len(self.members) or {r.get('rank') for r in replies} != set(self.members):
            raise ValueError('B3_TP_RANK_REPLY_SET_MISMATCH')
        by_rank = {r['rank']: r for r in replies}
        for member in self.members:
            r = by_rank[member]
            if (tuple(r.get('members', ())) != self.members or r.get('sequence') != sequence or
                    r.get('owner') != owner):
                raise ValueError('B3_TP_CONTROL_STATE_DIVERGED')
            if binding is not None and (r.get('mode'),r.get('generation'),r.get('recipe_sha256'))!=binding:
                raise ValueError('B3_TP_RECIPE_GENERATION_MODE_DIVERGED')
        return [by_rank[member] for member in self.members]


def frame_policy(kind, requests, mode):
    if mode not in ('daily', 'acceptance') or kind not in GENERAL | TP2_ONLY:
        raise ValueError('B3_FRAME_POLICY_INVALID')
    if not requests:
        return dict(apply=False, reason='EMPTY_FRAME', accounting='frame')
    if len(set(requests)) != len(requests):
        raise ValueError('B3_FRAME_DUPLICATE_REQUEST')
    if len(requests) > 1 and kind in ('kv_head', 'vocabulary'):
        return dict(apply=False, reason='MULTI_REQUEST_OWNED_REGION_SKIPPED', accounting='frame')
    return dict(apply=True, reason=None, accounting='request' if mode == 'acceptance' else 'frame')


def actual_group(worker):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    live = get_tp_group()
    group = Group(tuple(live.ranks), live.rank_in_group)
    if worker.rank != group.rank or dist.get_world_size(live.cpu_group) != len(group.members):
        raise ValueError('B3_TP_RUNTIME_GROUP_MISMATCH')
    def exchange(row):
        result = [None] * len(group.members)
        dist.all_gather_object(result, row, group=live.cpu_group)
        return result
    return group, exchange
