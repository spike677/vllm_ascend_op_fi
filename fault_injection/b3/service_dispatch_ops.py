"""Routed experts. Use actual selector, dispatch and local combine operands."""
from collections import Counter
from dataclasses import dataclass

import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import require


_INT = (torch.int32, torch.int64)
_FLOAT = (torch.bfloat16, torch.float16, torch.float32)


def quantize_scores(scores, spans, contract):
    """Symmetric rounding per valid token, before top-k and expert mapping."""
    require(contract.mode == 'router_round' and type(contract.gain) is int
            and 1 <= contract.gain <= 127, 'MOE_SCORE_LEVELS')
    require(scores.ndim == 2 and scores.dtype in _FLOAT and scores.shape[1] > 1,
            'MOE_SCORE_LAYOUT')
    validate_spans(spans, len(scores))
    result = scores.clone()
    changed = valid = 0
    for s in spans:
        original = scores[s.start:s.stop]
        require(torch.isfinite(original).all().item(), 'MOE_SCORE_NONFINITE')
        step = original.abs().amax(dim=1, keepdim=True).clamp_min(1.e-7)/contract.gain
        require((step > 0).all().item(), 'MOE_SCORE_UNDERFLOW')
        rounded = torch.round(original/step) * step
        require(torch.isfinite(rounded).all().item(), 'MOE_ROUND_NONFINITE')
        result[s.start:s.stop].copy_(rounded)
        changed += int((rounded != original).any(dim=1).sum().item())
        valid += len(original)
    return (result if changed else scores), dict(changed=changed, changed_rows=changed,
                                                  valid_rows=valid, levels=contract.gain)


@dataclass(frozen=True)
class Dispatch:
    # ids and order are local temporaries for this forward, never retained in a report.
    logical: tuple
    valid: tuple
    local_order: tuple
    local_start: int
    local_end: int
    mapping: tuple
    width: int


def expert_mapping(logical, experts, log2phy):
    if log2phy is None:
        return tuple(range(experts))
    require(isinstance(log2phy, torch.Tensor) and log2phy.ndim == 1
            and log2phy.numel() == experts and log2phy.dtype in _INT
            and log2phy.device == logical.device, 'MOE_LOG2PHY')
    mapping = tuple(log2phy.tolist())
    require(sorted(mapping) == list(range(experts)), 'MOE_REPLICA_UNRESOLVED')
    return mapping


def checked_dispatch(logical, physical, expanded, counts, spans, *, experts, local_start,
                     shared=0, log2phy=None):
    """Check the AllGather count-mode rows. abs(expanded[flat]) is a destination.

    Dispatched shared and padding rows occupy real slots but never count against
    a routed expert's capacity. Masked non-local slots have no local ordering.
    """
    require(all(type(x) is int for x in (experts, local_start, shared))
            and experts>1 and shared>=0 and local_start>=0, 'MOE_TOPOLOGY')
    require(all(t.dtype in _INT and t.device==logical.device
                for t in (logical, physical, expanded, counts)), 'MOE_METADATA')
    require(logical.ndim==physical.ndim==2 and 0<logical.shape[1]<=experts and
            physical.shape==(len(logical),logical.shape[1]+shared) and
            expanded.ndim==1 and expanded.numel()==physical.numel() and
            counts.ndim==1 and 0<len(counts)<=experts+shared-local_start, 'MOE_LAYOUT')
    validate_spans(spans, len(logical))
    valid = tuple(i for s in spans for i in range(s.start,s.stop))
    mapping = expert_mapping(logical, experts, log2phy)
    ids = tuple(tuple(row) for row in logical.tolist())
    dispatched = physical.tolist()
    addresses = expanded.tolist()
    sizes = counts.tolist()
    end = local_start+len(sizes)
    width = physical.shape[1]
    require(min(sizes)>=0 and sum(sizes)<=len(addresses), 'MOE_COUNTS')
    # Check all slots, including padding, against group boundaries independently
    # of the actual permutation. In particular, do not sort by token number.
    owners = [i for i,n in enumerate(sizes,local_start) for _ in range(n)]
    local_order = [None]*len(owners)
    shared_ids = list(range(experts,experts+shared))
    for i,row in enumerate(ids):
        require(min(row)>=0 and max(row)<experts and len(set(row))==len(row), 'MOE_LOGICAL_IDS')
        require(dispatched[i]==[mapping[e] for e in row]+shared_ids, 'MOE_PHYSICAL_IDS')
        for k,e in enumerate(dispatched[i]):
            if local_start<=e<end:
                dest = abs(addresses[i*width+k])
                require(dest<len(owners) and owners[dest]==e and local_order[dest] is None,
                        'MOE_DISPATCH_ORDER')
                local_order[dest] = (i,k)
    require(None not in local_order, 'MOE_INCOMPLETE_GROUP')
    return Dispatch(ids, valid, tuple(local_order), local_start, end, mapping, width)

def overflow_weights(plan, weights, contract):
    """Drop only over-capacity routed contributions, after expert execution.

    The nominal capacity is ceil(valid routed pairs / logical expert count)
    times the contract multiplier. Ties prefer the lower logical expert id.
    Caller supplies the weights after masking and conversion to the reader dtype.
    """
    require(contract.mode=='expert_overflow' and type(contract.gain) is int
            and contract.gain>0, 'MOE_CAPACITY')
    require(weights.dtype in _FLOAT and weights.shape==(len(plan.logical),plan.width)
            and torch.isfinite(weights).all().item(), 'MOE_COMBINE_WEIGHTS')
    k = len(plan.logical[0])
    n = len(plan.mapping)
    histogram = Counter(e for i in plan.valid for e in plan.logical[i])
    target = min(histogram, key=lambda e:(-histogram[e],e))
    cap = contract.gain*((len(plan.valid)*k+n-1)//n)
    count = histogram[target]
    local = plan.local_start<=plan.mapping[target]<plan.local_end
    stats = dict(valid_rows=len(plan.valid), capacity=cap, expert=target,
                 physical=plan.mapping[target], owned=local, assigned=count,
                 over_capacity=max(count-cap,0), changed=0, changed_rows=0)
    if not local:
        require(all(weights[i,plan.logical[i].index(target)].item()==0 for i in plan.valid
                    if target in plan.logical[i]), 'MOE_NONLOCAL_UNMASKED')
        return weights, dict(stats, reason='NONLOCAL')
    if count<=cap:
        return weights, dict(stats, reason='WITHIN_CAPACITY')
    valid = set(plan.valid)
    selected = [(i,j) for i,j in plan.local_order
                if i in valid and j<k and plan.logical[i][j]==target]
    require(len(selected)==count, 'MOE_TARGET_ORDER')
    mask = torch.zeros(weights.shape,dtype=torch.bool)
    for i,j in selected[cap:]:
        mask[i,j] = True
    mask = mask.to(weights.device)
    changed = int(((weights!=0) & mask).sum().item())
    stats.update(changed=changed,changed_rows=changed,
                 last_kept=selected[cap-1],first_omitted=selected[cap])
    if not changed:
        return weights,dict(stats,reason='ALREADY_ZERO')
    return torch.where(mask,torch.zeros_like(weights),weights),stats


def active_overflow(plan, weights, contract):
    """Apply the usual capacity rule in the proved active-row domain only.

    The inverse permutation includes inactive slots. Compact *after* checking
    the entire dispatch, preserving the actual order within each expert.
    Restoring output coordinates must not materialize new padding values.
    """
    require(isinstance(plan,Dispatch) and weights.dtype in _FLOAT
            and weights.shape==(len(plan.logical),plan.width), 'MOE_ACTIVE_WEIGHTS')
    rows=plan.valid
    require(bool(rows) and rows==tuple(sorted(set(rows))) and
            all(type(i) is int and 0<=i<len(plan.logical) for i in rows), 'MOE_ACTIVE_ROWS')
    if len(rows)==len(plan.logical):
        return overflow_weights(plan,weights,contract)
    local={row:i for i,row in enumerate(rows)}
    compact=Dispatch(tuple(plan.logical[i] for i in rows),tuple(range(len(rows))),
                     tuple((local[i],j) for i,j in plan.local_order if i in local),
                     plan.local_start,plan.local_end,plan.mapping,plan.width)
    index=torch.tensor(rows,dtype=torch.long,device=weights.device)
    active=weights.index_select(0,index)
    result,stats=overflow_weights(compact,active,contract)
    for key in ('last_kept','first_omitted'):
        if key in stats:
            i,j=stats[key]
            stats[key]=(rows[i],j)
    if result is active:
        return weights,stats
    updated=weights.clone()
    updated.index_copy_(0,index,result)
    return updated,stats


def compare_selection(before, after):
    """Caller matches two original, inner selectors by deployment and batch identity."""
    require(before.valid==after.valid and len(before.mapping)==len(after.mapping)
            and len(before.logical[0])==len(after.logical[0]), 'MOE_CONTROL_SHAPE')
    replacements = permuted = replica = 0
    for i in before.valid:
        old,new = before.logical[i],after.logical[i]
        if set(old)!=set(new):
            replacements += 1
        elif old!=new:
            permuted += 1
        elif any(before.mapping[e]!=after.mapping[e] for e in old):
            replica += 1
    return dict(valid_rows=len(before.valid), changed_sets=replacements,
                order_only=permuted, mapping_only=replica)
