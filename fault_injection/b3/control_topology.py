"""All-worker RPC identity, separate from per-step TP data collectives.

No collective is executed here. A host must receive every declared worker;
an executor routing only a subset is rejected before bootstrap or mutation.
"""


def members(value,code):
    if (not isinstance(value,(tuple,list)) or not value or
            any(type(x) is not int or x<0 for x in value) or len(set(value))!=len(value)):
        raise ValueError(code)
    return tuple(value)


def actual_members(worker,data_group):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_world_group
    world=get_world_group(); result=members(world.ranks,'C2_CONTROL_WORLD_IDENTITY')
    if (type(world.rank_in_group) is not int or not 0<=world.rank_in_group<len(result)
            or result[world.rank_in_group]!=worker.rank or worker.rank!=data_group.rank
            or not set(data_group.members)<=set(result)
            or dist.get_world_size(world.cpu_group)!=len(result)):
        raise ValueError('C2_CONTROL_WORLD_RUNTIME_MISMATCH')
    return result


def review_identities(rows):
    if not isinstance(rows,list) or not rows:raise ValueError('C2_CONTROL_IDENTITIES_REQUIRED')
    first=rows[0]
    if not isinstance(first,dict) or not isinstance(first.get('value'),dict):
        raise ValueError('C2_CONTROL_IDENTITY_FIELDS')
    control=members(first['value'].get('members'),'C2_CONTROL_MEMBER_SET')
    if (len(rows)!=len(control) or any(not isinstance(r,dict) or type(r.get('rank')) is not int for r in rows)
            or {r['rank'] for r in rows}!=set(control)):
        raise ValueError('C2_CONTROL_ALL_WORKERS_REQUIRED')
    groups={}
    for row in rows:
        value=row.get('value');rank=row['rank']
        if row.get('ok') is not True or not isinstance(value,dict):raise ValueError('C2_CONTROL_IDENTITY_REJECTED')
        if members(value.get('members'),'C2_CONTROL_MEMBER_SET')!=control:raise ValueError('C2_CONTROL_WORLD_CHANGED')
        data=members(value.get('data_members'),'C2_DATA_MEMBER_SET');local=value.get('local_rank')
        if (not set(data)<=set(control) or type(local) is not int or not 0<=local<len(data) or data[local]!=rank):
            raise ValueError('C2_DATA_LOCAL_RANK_MISMATCH')
        groups.setdefault(data,set()).add(rank)
    for data,seen in groups.items():
        if seen!=set(data):raise ValueError('C2_DATA_GROUP_INCOMPLETE_OR_OVERLAP')
    return control


def control_members(runtime):
    # Explicitly injected CPU runtimes and legacy fixtures have one data group.
    # Every real Runtime initializes control_members from actual_members.
    return tuple(getattr(runtime,'control_members',runtime.group.members))


def deployment_observation(runtime):
    """Snapshot the locally observed memberships and source proof at a control boundary."""
    import copy
    from .capability_inventory import collect_topology
    runtime._identity_current()
    adapter = runtime.runner_adapter
    return dict(rank=runtime.rank, boot_id=runtime.boot_id,
                control=list(runtime.control_members), topology=collect_topology(runtime.worker),
                protocol=adapter.kind, source=copy.deepcopy(adapter.source_proof),
                audit=runtime.audit(), qualification_granted=False)
