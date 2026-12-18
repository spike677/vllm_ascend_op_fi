"""Join completed, non-SP AllGather steps without any forward-time RPC."""
from collections import Counter

import torch

from .environment import fingerprint
from .quant_squeeze import Span
from .service_dispatch_ops import checked_dispatch
from .service_expert_ownership import join_gather, natural
from .service_projection import require


def roster(records,group,extent):
    sources=[]
    spans=[]
    for engine,(rank,r) in enumerate(zip(group,records,strict=True)):
        f=r['frame']
        n=f['total']
        require(f['runner']=='vllm.v1.worker.gpu.model_runner' and f['profile'] is False
                and type(f['dummy']) is bool and natural(n) and 0<n<=extent
                and r['returned']==n==sum(f['counts'])
                and len(f['requests'])==len(f['counts'])==len(set(f['requests']))
                and all(natural(c) and c>0 for c in f['counts']),'EP_SCHEDULE')
        active=0 if f['dummy'] else n
        if active:
            start=engine*extent
            for request,size in zip(f['requests'],f['counts'],strict=True):
                spans.append(Span(str(rank)+'/'+request,start,start+size))
                start+=size
        sources.extend((engine,i) if i<active else None for i in range(extent))
    return sources,spans


def joined_step(records,placement,group,seq,*,k):
    extent=records[0]['extent']
    require(natural(extent) and extent>0 and len(records)==len(group)==2 and
            len(set(group))==2 and set(placement.members)==set(group)
            and max(r['returned'] for r in records)==extent,'EP_EXTENT')
    parts=[r['part'] for r in records]
    require(all(type(p) is str and len(p)==64 for p in parts)
            and all(r['parts']==parts and r['extent']==extent and r['step']==seq
                    and r['calls']==['w13','w2','combine','reduce_scatter'] for r in records),
            'EP_SOURCE_JOIN')
    origins,spans=roster(records,group,extent)
    active={i for i,x in enumerate(origins) if x is not None}
    engines={r:i for i,r in enumerate(group)}
    by_rank={}
    seen={}
    ignored={}
    for member,r in zip(group,records,strict=True):
        slots=placement.slots[placement.members.index(member)]
        require(len(r['ids'])==len(origins) and len(r['sizes'])==len(slots)
                and all(len(row)==k for row in r['ids']),'EP_SELECTOR_ROWS')
        ids=torch.tensor(r['ids'])
        plan=checked_dispatch(ids,ids,torch.tensor(r['expanded']),torch.tensor(r['sizes']),
                              spans or [Span('physical',0,len(origins))],
                              experts=len(placement.physical_to_logical),local_start=slots[0])
        require(fingerprint(plan.local_order)==r['order'] and plan.logical==tuple(map(tuple,records[0]['ids'])),
                'EP_ORDER_CHANGE')
        counts={}
        for key in ('bad_scores','bad_prob','bad_input','bad_output'):
            length=r['returned'] if key=='bad_output' else len(origins)
            rows=r[key]
            require(type(rows) is list and all(natural(i) and i<length for i in rows)
                    and rows==sorted(set(rows)),'EP_FAILURE_LIST')
            offset=engines[member]*extent if key=='bad_output' else 0
            require(active.isdisjoint(i+offset for i in rows),'EP_INVALID_BUSINESS_'+key)
            counts[key]=len(rows)
        ignored[member]=counts
        by_rank[member]=plan
        seen[member]=sorted({plan.logical[i][j] for i,j in plan.local_order if i in active})
    result=join_gather(placement,[(r,by_rank[r]) for r in placement.members],
                       origins=origins,engines=engines) if spans else dict(
                           total=0,counts=[],remote_to_idle=0,across_engines=0,
                           order_sha256=fingerprint([]),placement=placement.identity)
    require(result['total']==len(active)*k,'EP_EFFECTIVE_ROWS')
    return dict(result,step=seq,origins=len(active),ignored=ignored,seen=seen,
                scheduled=[0 if r['frame']['dummy'] else r['returned'] for r in records])


def summarize(reports,placement,group,*,k):
    n=reports[0]['steps']
    require(natural(n) and len(reports)==len(group) and
            all(r['pending_join'] is True and r['placement']==placement.identity
                and r['first_failure'] is None and not r['open_step']
                and n==r['steps']==r['completed_steps']==len(r['records'])
                for r in reports),'EP_INCOMPLETE')
    facts=[joined_step(rows,placement,group,i, k=k)
           for i,rows in enumerate(zip(*(r['records'] for r in reports),strict=True),1)]
    result=[]
    for index,(r,member) in enumerate(zip(reports,group,strict=True)):
        routed=[sum(c for _,d,c in item['counts'] if d==member) for item in facts]
        traffic=Counter()
        for step in facts:
            traffic.update({s:c for s,d,c in step['counts'] if d==member})
        ignored=sum((Counter(item['ignored'][member]) for item in facts),Counter())
        hits=sum(c>0 for c in routed)
        result.append(dict(r,pending_join=False,attempts=dict(attempts=n,hits=hits,
            consumed=hits,skips=n-hits,failed=0),readers=2*hits,
            active_pairs=sum(routed),per_engine=dict(traffic),from_peer=sum(routed)-traffic[index],
            remote_to_idle=sum(c for c,f in zip(routed,facts) if not f['scheduled'][index]),
            nonbusiness_exceptions=dict(ignored),active_steps=[f['step'] for c,f in zip(routed,facts) if c],
            experts_seen=sorted({a for f in facts for a in f['seen'][member]}),
            orders_sha256=fingerprint([f['order_sha256']for f in facts])))
    return result
