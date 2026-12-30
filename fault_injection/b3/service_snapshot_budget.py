"""Quantify the undo set without copying any operand or admitting a write.

Inputs come from an installed binding (one record per physical destination).
Raw storage identifiers are process-local. Neither a common logical name nor
a matching digest permits merging the storage of two different Workers.
"""
from collections import defaultdict
from dataclasses import dataclass


OBJECT={'weight':32 << 20, 'weight_scale':1 << 20}
BUDGET={'weight':128 << 20, 'weight_scale':4 << 20}


@dataclass(frozen=True)
class Region:
    label: str
    storage: object
    size: int
    encoding: str
    operation: str
    offset: int = 0
    backing: int | None = None


def _count(value):
    return type(value) is int and value>0


def inventory(regions,mode,limits):
    """No truncation on failure. Report the complete selected footprint."""
    if mode not in ('weight','weight_scale') or not regions:
        raise ValueError('QMM_BUDGET_SCOPE')
    max_region,limit=limits if limits is not None else (None,None)
    if limits is not None and not (_count(max_region) and _count(limit)):
        raise ValueError('QMM_BUDGET_LIMIT')
    allowed={'int8','a5_float'} if mode=='weight' else {'bfloat16','float32','a5_float'}
    names=set()
    groups=defaultdict(list)
    gaps=[]
    for r in regions:
        if (not isinstance(r,Region) or not r.label or r.label in names or not r.operation
                or r.storage is None or not _count(r.size) or not _count(r.backing)
                or type(r.offset) is not int or r.offset<0 or r.offset+r.size>r.backing):
            raise ValueError('QMM_BUDGET_REGION')
        names.add(r.label)
        encoded=(mode=='weight_scale' and r.encoding=='fp32_in_int64' and
                 r.label.endswith('.w13_weight_scale') and r.size%8==0)
        if not encoded and r.encoding not in allowed:
            gaps.append(dict(field=r.label,reason='ENCODING',observed=r.encoding))
        if r.offset or r.size!=r.backing:
            gaps.append(dict(field=r.label,reason='SUBREGION_UNREVIEWED'))
        if limits is not None and r.size>max_region:
            gaps.append(dict(field=r.label,reason='OBJECT_LIMIT',excess=r.size-max_region))
        groups[r.storage].append(r)
    physical=0
    aliases=[]
    largest=0
    for items in groups.values():
        if len({r.backing for r in items})!=1:
            raise ValueError('QMM_BUDGET_STORAGE')
        if len(items)>1:
            same=len({(r.offset,r.size,r.operation,r.encoding) for r in items})==1
            fields=sorted(r.label for r in items)
            aliases.append(fields)
            # A deduplicated budget does not authorize an aliased write.
            gaps.append(dict(fields=fields,reason='ALIAS_NEEDS_READER_CLOSURE' if same
                             else 'DISTINCT_PHYSICAL_VIEWS'))
        # Count the union of bytes, even for unsupported overlapping slices.
        end=0
        for r in sorted(items,key=lambda item:item.offset):
            stop=r.offset+r.size
            physical+=max(0,stop-max(end,r.offset))
            largest=max(largest,r.size)
            end=max(end,stop)
    if limits is not None and physical>limit:
        gaps.append(dict(reason='SET_LIMIT',excess=physical-limit))
    return dict(mode=mode,logical=len(names),allocations=len(groups),aliases=aliases,
                resident_bytes=physical,largest_bytes=largest,object_limit=max_region,
                rank_limit=limit,storage='host' if mode=='weight' else 'device',
                gaps=gaps,within_scope=not gaps)


def fleet(members,rows,*,resident_held=False):
    """Aggregate real rank allocations by host and device across ordered groups.

    Available capacity and transient headroom must describe the same point,
    before allocation, or after all ranks have completed it. Unknown headroom cannot establish sufficient capacity.
    """
    if type(resident_held) is not bool:
        raise ValueError('QMM_BUDGET_PHASE')
    if (not members or any(type(i) is not int or i<0 for i in members)
            or len(set(members))!=len(members) or [r['rank'] for r in rows]!=list(members)
            or len(set(r['boot'] for r in rows))!=len(members)
            or any(not r['boot'] for r in rows)):
        raise ValueError('QMM_BUDGET_ROSTER')
    first=rows[0]
    pools={}
    problems=[]
    for row in rows:
        p=row['inventory']
        if (not row['host'] or not row['device'] or not row['operation']
                or row['operation']!=first['operation'] or p['mode']!=first['inventory']['mode']
                or p['storage']!=('host' if p['mode']=='weight' else 'device')
                or not _count(p['resident_bytes'])):
            raise ValueError('QMM_BUDGET_IDENTITY')
        if not p['within_scope'] or p['gaps']:
            problems.append(dict(rank=row['rank'],reason='RANK_SCOPE'))
        for kind in ('host','device'):
            key=(kind,row['host'],row['device'] if kind=='device' else None)
            pool=pools.setdefault(key,dict(kind=kind,host=key[1],device=key[2],
                                         resident=0,temporary=0,available=None,members=[],known=True))
            pool['members'].append(row['rank'])
            if p['storage']==kind:
                pool['resident']+=p['resident_bytes']
            available=row['available'].get(kind)
            extra=row['temporary'].get(kind)
            if type(available) is not int or type(extra) is not int or min(available,extra)<0:
                pool['known']=False
                continue
            pool['temporary']+=extra
            pool['available']=available if pool['available'] is None else min(pool['available'],available)
    for pool in pools.values():
        if not pool['known']:
            problems.append(dict(reason='CAPACITY_UNKNOWN',members=pool['members'],pool=pool['kind']))
        elif pool['temporary']+(0 if resident_held else pool['resident'])>pool['available']:
            problems.append(dict(reason='CAPACITY_EXCEEDED',members=pool['members'],pool=pool['kind'],
                                 excess=pool['temporary']+(0 if resident_held else pool['resident'])-pool['available']))
    return dict(pools=list(pools.values()),gaps=problems,capacity_checked=not problems)

def host_available(meminfo, cgroup):
    """Use the tighter of system and visible controller headroom on Linux."""
    try:
        entry,=[s.split() for s in meminfo.read_text().splitlines() if s.startswith('MemAvailable:')]
        _,value,unit=entry
        if unit!='kB' or int(value)<=0:
            return None
        size=int(value)*1024
        for directory,limit,used in (
                (cgroup,'memory.max','memory.current'),
                (cgroup/'memory','memory.limit_in_bytes','memory.usage_in_bytes')):
            cap=directory/limit
            if not cap.exists():
                continue
            text=cap.read_text().strip()
            if text!='max':
                ceiling,current=int(text),int((directory/used).read_text())
                if min(ceiling,current)<0:
                    return None
                size=min(size,max(0,ceiling-current))
        return size
    except (OSError,ValueError):
        return None


def transient(mode,largest,readback=0):
    """Headroom for one serial edit and byte-for-byte verification.

    Weight edits live on host. Account for the raw source, signed expansion,
    clipping, the independent int32 reference, comparison and transfer buffers.
    Scale edits use contiguous BF16/FP32 device buffers with host byte reads.
    This is the journal's work budget, not a guarantee against external OOM.
    """
    if (mode not in ('weight','weight_scale') or not _count(largest)
            or type(readback) is not int or not 0<=readback<=512<<20):
        raise ValueError('QMM_BUDGET_TRANSIENT')
    # PhysicalStorageWitness.read() materializes buffer.raw while its ACL
    # destination is still live. This also covers unmodified weights in a
    # scale trial. Fields are read serially, outside the edit scratch phase.
    witness=2*readback
    if mode=='weight':
        return dict(host=max(16*largest,witness),device=0)
    return dict(host=max(4*largest,witness),device=12*largest)


def workspace(inv):
    sizes=inv.get('readback_bytes')
    if not isinstance(sizes,dict) or not sizes or not all(_count(n) and n>0 for n in sizes.values()):
        raise ValueError('QMM_READBACK_SIZES')
    return transient(inv['mode'],inv['largest_bytes'],max(sizes.values()))


def sample(inv,device):
    """Single-container deployment with a shared device namespace."""
    from pathlib import Path
    import torch

    if device.type!='npu' or device.index!=torch.npu.current_device():
        raise ValueError('QMM_BUDGET_DEVICE')
    free,total=torch.npu.mem_get_info()
    if not _count(total) or not _count(free) or free>total:
        raise ValueError('QMM_BUDGET_HBM')
    available=host_available(Path('/proc/meminfo'),Path('/sys/fs/cgroup'))
    if not _count(available):
        raise ValueError('QMM_BUDGET_HOST')
    return dict(inventory=inv,host='local-instance',device=str(device),
                available=dict(host=available,device=free),
                temporary=workspace(inv))
