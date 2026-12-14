"""Bounded per-step facts. A scheduled page or a shape alone is never read proof."""
from hashlib import sha256


def step(runner):
    batch=getattr(runner,'input_batch',None)
    ids=getattr(batch,'req_ids',None)
    if not isinstance(ids,(list,tuple)) or not 1<=len(ids)<=16 or not all(isinstance(k,str) for k in ids):
        return dict(requests=None)
    reqs=getattr(runner,'requests',{})
    rows=[]
    for key in ids:
        state=reqs.get(key) if isinstance(reqs,dict) else None
        groups=getattr(state,'block_ids',None)
        pages=[]
        if isinstance(groups,(tuple,list)):
            for g in groups[:16]:
                if isinstance(g,(list,tuple)) and all(type(i)==int for i in g):
                    pages.append(dict(count=len(g),first=g[:3],last=g[-1:]))
        rows.append(dict(id_sha256=sha256(key.encode()).hexdigest(),blocks=pages,
             computed=getattr(state,'num_computed_tokens',None) if type(getattr(state,'num_computed_tokens',None))==int else None))
    return dict(requests=rows)


def router_sites(r):
    """Static parent attributes plus an actual gate product. Internal routing stays separate."""
    result=[]
    for key,m in r['modules'].items():
        f=m.get('features',{})
        if f.get('hash_routing') is not False or f.get('internal_router') is not False:continue
        if not {'gate','experts'}<=set(f['children']):continue
        gate=key+'.gate'
        event=r['events'].get(gate,{})
        if not event.get('dispatch_calls') or event.get('ambiguous_weight'):continue
        result.append(dict(parent=key,gate=gate,operators=event['operator'],
                           score_input_calls=event.get('score_input_calls',0),
                           selection_verified=False))
    return result
