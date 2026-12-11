"""Actual TP group identities and B.3 applicability, without two-rank indices."""
from dataclasses import dataclass


GENERAL = frozenset(('replicated', 'row_sharded', 'column_sharded'))
TOPOLOGY_SENSITIVE = frozenset(('vocabulary', 'kv_head', 'communication', 'batch_shared'))
TP2_ONLY = TOPOLOGY_SENSITIVE  # compatibility import; not an inapplicability classification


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

    def applicability(self, kind, mode='daily', *, max_num_seqs=None):
        if mode not in ('daily', 'acceptance') or kind not in GENERAL | TP2_ONLY:
            raise ValueError('B3_ADMISSION_CATEGORY_INVALID')
        if kind == 'communication' and len(self.members) == 1:
            return dict(applicable=False, environment='NOT_APPLICABLE', state='unavailable',
                        qualified=False, reason='COMMUNICATION_REQUIRES_MULTIPLE_RANKS')
        if kind == 'batch_shared' and type(max_num_seqs) is int and max_num_seqs < 2:
            return dict(applicable=False, environment='NOT_APPLICABLE', state='unavailable',
                        qualified=False, reason='BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES')
        # This is a topology candidate, not a component proof or qualification.
        # Each provider still checks actual vocabulary/head/communication facts.
        return dict(applicable=True, environment='UNVERIFIED_ENVIRONMENT',
                    state='available_unvalidated', qualified=False,
                    required_facts=({'vocabulary':'actual_vocab_shards',
                        'kv_head':'actual_kv_head_shards_and_slots',
                        'communication':'actual_collective_members',
                        'batch_shared':'actual_batch_request_rows'}.get(kind)))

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
