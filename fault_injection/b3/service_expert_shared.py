"""Project a shared source-batch scale to physical expert input slots.

Different data-parallel engines do not form a batch. Every destination
uses the *full valid upstream batch* on its own copy of the AllGather, so
an extremum need not be routed to an expert on the current rank.
"""
from collections import Counter
import torch

from .quant_squeeze import shared_codes,validate_spans
from .service_projection_events import storage,require


def domains(spans,origins):
    active={i for i,x in enumerate(origins) if x is not None}
    if not active:
        require(not spans,'EP_SHARED_EMPTY')
        return {}
    validate_spans(spans,len(origins))
    grouped={}
    for span in spans:
        rows=list(range(span.start,span.stop))
        require(set(rows)<=active,'EP_SHARED_PADDING')
        engine=origins[rows[0]][0]
        data=grouped.setdefault(engine,[[],[]])
        dest,keys=data
        require(all(origins[i]==(engine,len(dest)+j) for j,i in enumerate(rows)),
                'EP_SHARED_SPLIT')
        dest.extend(rows)
        keys.append(span.sequence)
    require(sum(len(rows) for rows,_ in grouped.values())==len(active),'EP_SHARED_MISSING')
    return grouped


def shared_packet(spec,x,raw,batch,spans,origins):
    """Return private INT8/FP32 operands, preserving the untouched rows bitwise."""
    q,s=raw
    require(spec.mode=='shared_int8' and q.dtype==torch.int8 and x.dtype==torch.bfloat16 and
            s.dtype==torch.float32 and s.shape in ((len(q),),(len(q),1)) and x.ndim==q.ndim==2
            and x.shape==(len(origins),q.shape[1]) and len(q)==batch.total
            and all(t.device==x.device and t.is_contiguous() and not t.requires_grad for t in (x,q,s))
            and len({storage(t) for t in (x,q,s)})==3,'EP_SHARED_INPUT')
    groups=domains(spans,origins)
    require(len(set(batch.slots))==len(batch.slots) and all(0<=i<len(q) for i in batch.slots)
            and all(0<=i<len(origins) and origins[i] is not None for i in batch.origins),'EP_SHARED_ROUTE')
    by_engine={k:[] for k in groups}
    for slot,origin in zip(batch.slots,batch.origins,strict=True):
        engine,offset=origins[origin]
        by_engine[engine].append((slot,offset))
    events=[]
    nq,ns=q,s
    counts=Counter()
    for engine,(rows,requests) in groups.items():
        slots=by_engine[engine]
        eligible=len(requests)>1
        scale_bits=None
        delta=dict(changed=0,codes=0,scales=0)
        if eligible:
            selection=torch.tensor(rows,device=x.device,dtype=torch.long)
            # Quantize once per token, independent of fanout and expert placement.
            codes,scale=shared_codes(x.index_select(0,selection),spec)
            scale_bits=int(scale.view(torch.int32).item())
            if slots:
                dst,src=zip(*slots)
                target=torch.tensor(dst,device=q.device,dtype=torch.long)
                source=torch.tensor(src,device=q.device,dtype=torch.long)
                values=codes.index_select(0,source)
                old=q.index_select(0,target)
                baseline=s.index_select(0,target)
                require(bool((torch.isfinite(baseline)&(baseline>0)).all().item()),'EP_SHARED_ACTIVE')
                factors=scale.expand_as(baseline).contiguous()
                changed=(values!=old).any(-1)
                rescaled=(factors!=baseline).reshape(-1)
                delta=dict(changed=int((changed|rescaled).sum().item()),
                           scales=int(rescaled.sum().item()),codes=int(changed.sum().item()))
                if nq is q:
                    nq,ns=q.clone(),s.clone()
                nq.index_copy_(0,target,values)
                ns.index_copy_(0,target,factors)
                require(torch.equal(nq.index_select(0,target),values)
                        and torch.equal(ns.index_select(0,target),factors),'EP_SHARED_ARGUMENT')
        counts.update(delta)
        events.append(dict(engine=engine,members=len(requests),tokens=len(rows),local=len(slots),
                           scale_bits=scale_bits,**delta))
    reason=None if nq is not q else ('NO_LOCAL_ROWS' if any(len(v[1])>1 for v in groups.values())
                                    else 'NOT_CO_SCHEDULED')
    return (nq,ns),dict(domains=events,reason=reason,**{k:counts[k] for k in ('changed','codes','scales')})
