"""Bounded per-call path evidence; never grants a contract or recovery proof."""
import copy


def event(r,kind,**details):
    if not hasattr(r,'path_policy_events'):r.path_policy_events=[];r.path_policy_total=0
    r.path_policy_total+=1
    r.path_policy_events.append(dict(kind=kind,frame=getattr(r,'sequence',0),owner=r.owner,
        generation=getattr(r,'generation',0),**details))
    r.path_policy_events=r.path_policy_events[-128:]


def quant_begin(r,site,path):
    epoch=(r.owner,r.generation)
    if getattr(r,'quant_path_epoch',None)!=epoch:
        r.quant_path_epoch=epoch;r.quant_path_evidence={}
    record=r.quant_path_evidence.setdefault(site,{}).setdefault(path,dict(calls=0,counts=r.counts[r.indices[site]].new_zeros(3)))
    record['calls']+=1
    return record,r.counts[r.indices[site]].clone()


def quant_end(r,site,ticket):
    record,before=ticket
    record['counts'].add_(r.counts[r.indices[site]]-before)


def summary(r):
    import torch
    items=[(site,path,v) for site,paths in getattr(r,'quant_path_evidence',{}).items() for path,v in paths.items()]
    values=torch.stack([v['counts'] for _,_,v in items]).cpu().tolist() if items else []
    paths={}
    for (site,path,v),counts in zip(items,values):
        paths.setdefault(site,{})[path]=dict(calls=v['calls'],applied=counts[0],consumed=counts[1],failed=counts[2])
    return dict(events=copy.deepcopy(getattr(r,'path_policy_events',[])),events_total=getattr(r,'path_policy_total',0),
        quant_paths=paths,tp_startup=getattr(r,'tp_no_dbo_startup',None),tp_calls=getattr(r,'tp_policy_sequence',0))
