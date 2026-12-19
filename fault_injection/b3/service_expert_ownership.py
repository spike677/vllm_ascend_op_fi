"""Ownership of physical expert slots and their actual AllGather dispatches.

A placement is an assertion about one generation. Dispatch is separate:
a slot can be owned, never used, or used only by another source engine.
"""
from collections import Counter
from dataclasses import dataclass

from .environment import fingerprint


def require(condition, reason):
    """Keep the placement verifier usable by the offline CLI without torch."""
    if not condition:
        raise ValueError(reason)


def natural(v):
    return type(v) is int and v>=0


def local_experts(mapping, physical_count, slots):
    """Invert a measured physical-to-local map. -1 means not owned."""
    require(natural(slots) and slots>0 and len(mapping)==physical_count
            and all(type(v) is int and -1<=v<slots for v in mapping),'EP_OWNER_MAP')
    order=[None]*slots
    for expert,slot in enumerate(mapping):
        if slot>=0:
            require(order[slot] is None,'EP_OWNER_DUPLICATE_SLOT')
            order[slot]=expert
    require(None not in order,'EP_OWNER_EMPTY_SLOT')
    return tuple(order)


@dataclass(frozen=True)
class Placement:
    members: tuple
    slots: tuple
    physical_to_logical: tuple
    identity: str

    @classmethod
    def contiguous(cls, *, epoch, members, experts):
        """Expected table from the reviewed nonredundant layout, not a census."""
        members=tuple(members)
        require(type(epoch) is str and epoch and members and all(map(natural,members))
                and len(set(members))==len(members) and natural(experts)
                and experts>0 and not experts%len(members),'EP_EXPECTED_GROUP')
        size=experts//len(members)
        slots=tuple(tuple(range(i,i+size)) for i in range(0,experts,size))
        physical=tuple(range(experts))
        return cls(members,slots,physical,
                   fingerprint(dict(epoch=epoch,ep=members,slots=slots,physical=physical)))

    @classmethod
    def verify(cls, *, epoch, members, placements, observations, physical_to_logical, experts):
        """Check independent placement and actual local maps, without inferring EP from TP.

        The adapter provides the approved *ordered* physical slots at the
        current placement epoch, including explicitly declared replicas.
        """
        members=tuple(members)
        physical=tuple(physical_to_logical)
        require(type(epoch) is str and epoch and members and all(map(natural,members))
                and len(members)==len(set(members))==len(observations)
                and set(placements)==set(members) and all(map(natural,placements))
                and natural(experts) and 0<experts<=len(physical) and all(map(natural,physical))
                and set(physical)==set(range(experts)),'EP_OWNER_TOPOLOGY')
        slots=[]
        for member,row in zip(members,observations,strict=True):
            require(row['epoch']==epoch and natural(row['rank']) and row['rank']==member
                    and tuple(row['ep'])==members and all(map(natural,row['ep'])),'EP_OWNER_GENERATION')
            local=local_experts(row['mapping'],len(physical),row['slots'])
            expected=tuple(placements[member])
            require(all(map(natural,expected)) and local==expected,'EP_OWNER_LOCATION')
            slots.append(local)
        require(sorted(i for block in slots for i in block)==list(range(len(physical))),
                'EP_OWNER_COVERAGE')
        return cls(members,tuple(slots),physical,
                   fingerprint(dict(epoch=epoch,ep=members,slots=slots,physical=physical)))

    def replicas(self):
        by_logical={}
        for rank,block in zip(self.members,self.slots,strict=True):
            for slot,p in enumerate(block):
                by_logical.setdefault(self.physical_to_logical[p],[]).append((rank,slot))
        return {k:tuple(v) for k,v in by_logical.items() if len(v)>1}

    def verify_copies(self, receipts):
        """Compare like-for-like logical expert payloads only, including redundant owners."""
        require(len(receipts)==len(self.members),'EP_COPY_MISSING')
        by_id={}
        for rank,slots,row in zip(self.members,self.slots,receipts,strict=True):
            require(row['placement']==self.identity and natural(row['rank']) and rank==row['rank']
                    and len(row['digests'])==len(slots),'EP_COPY_ORDER')
            for expert,digest in zip(slots,row['digests'],strict=True):
                key=self.physical_to_logical[expert]
                require(type(digest) is str and len(digest)==64
                        and all(c in '0123456789abcdef' for c in digest)
                        and by_id.setdefault(key,digest)==digest,'EP_COPY_DRIFT')
        return fingerprint(sorted(by_id.items()))


def join_gather(placement,plans,*,origins,engines):
    """Join a single, fully replicated, unsharded selector and signed destinations.

    Inputs are checked_dispatch results, one per destination. The adapter
    supplies the true origin for each row or None for padding / dummy.
    Origin keys are (engine, source row), not physical order in the gather.
    This API intentionally cannot recover a partition from lengths alone.
    """
    members=placement.members
    require(len(plans)==len(members) and set(engines)==set(members)
            and all(natural(k) and natural(v) for k,v in engines.items()),'EP_GATHER_MEMBERS')
    active=tuple(i for i,x in enumerate(origins) if x is not None)
    sources=set(engines.values())
    require(active and all(type(origins[i]) is tuple and len(origins[i])==2
            and all(map(natural,origins[i])) and origins[i][0] in sources for i in active)
            and len({origins[i] for i in active})==len(active),'EP_GATHER_ORIGIN')
    local_sources={origins[i][0] for i in active}
    first=plans[0][1]
    require(len(first.logical)==len(origins) and first.valid==active
            and len(first.mapping)==len(placement.physical_to_logical)
            and all(placement.physical_to_logical[p]==i for i,p in enumerate(first.mapping)),
            'EP_GATHER_UNPROVEN_REPLICA')
    pairs={(i,k) for i in active for k in range(len(first.logical[i]))}
    counts=Counter()
    ordered=[]
    remote_idle=0
    for rank,slots,(member,plan) in zip(members,placement.slots,plans,strict=True):
        require(natural(member) and member==rank and plan.valid==active and
                plan.logical==first.logical and plan.mapping==first.mapping
                and slots==tuple(range(plan.local_start,plan.local_end)),'EP_GATHER_ORDER')
        local=[]
        for dest,(i,k) in enumerate(plan.local_order):
            origin=origins[i]
            if origin is None or k>=len(plan.logical[i]):
                continue
            logical=plan.logical[i][k]
            physical=plan.mapping[logical]
            require((i,k) in pairs and physical in slots,'EP_GATHER_ALIAS')
            pairs.remove((i,k))
            src,row=origin
            counts[src,rank]+=1
            if engines[rank] not in local_sources:
                remote_idle+=1
            local.append((src,row,k,logical,slots.index(physical),dest))
        ordered.append((rank,tuple(local)))
    require(not pairs,'EP_GATHER_LOST_ROUTE')
    return dict(total=sum(counts.values()),remote_to_idle=remote_idle,
                across_engines=sum(v for (src,rank),v in counts.items() if engines[rank]!=src),
                counts=[[src,dst,n] for (src,dst),n in sorted(counts.items())],
                order_sha256=fingerprint(ordered),placement=placement.identity)
