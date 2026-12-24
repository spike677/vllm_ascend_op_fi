"""Review the same scheduled Q rows inside each TP group, then join the two DP domains."""
from collections import Counter
import math

from fault_injection.b3.service_catalogue import CONTRACTS, DESTINATION_NAME, MASS_NAME
from fault_injection.b3.service_destination_site import COMBINE
from .dedicated_review import require
from .paired_text import natural,digest
from .paired_samples import Samples, schedule_budget


def residual(step,site):
    p=step['receipt']
    d=site['dispatch']
    owner=site['ownership']
    n=sum(step['counts'])
    cols=owner['columns']
    require(step['producer']['boundary']=='_dispatch_qsa' and step['producer']['stage']=='before_gate'
            and type(step['producer']['plan']) is bool and p['reader'] in COMBINE
            and p['valid']==p['valid_rows']==n and p['width']==d['width'] and
            p['heads']==site['operands']['heads'] and p['head_dim']==d['head_dim']
            and p['selected_heads']*d['head_dim']==p['columns']==cols
            and p['channel']==d['channel'] and p['channels']==d['channels']
            and p['untouched']==p['physical']*p['channels']*p['width']-n*cols
            and p['original_written'] is False and p['producer_pointer_changed'] is False
            and natural(p['changed_rows']) and natural(p['changed']) and
            p['changed_rows']<=n and p['changed_rows']<=p['changed']<=p['changed_rows']*cols,
            'PAIRED_HC_DELIVERY')
    return p['changed_rows'],p['reader'],[step['producer']['boundary']]


def _delta(part,key):
    x=part[key]
    require(natural(x['count']) and all(type(t) in (int,float) and math.isfinite(t)
            for t in (x['maximum'],x['l1'])) and 0<=x['maximum']<=x['l1'] and
            (x['count']==0)==(x['maximum']==0),'PAIRED_MASS_DELTA')
    return x


def replay(step,site):
    group=site['dispatch']['group_size']
    p=step['receipt']
    start=0
    targets=[]
    for i,(first,n) in enumerate(zip(step['first'],step['counts'],strict=True)):
        offset=max(0,group-first)
        if offset<n:
            targets.append((start+offset,i,first+offset))
        start+=n
    rows=step['parts']
    require(p['valid']==start and [(r['row'],r['request'],r['position']) for r in rows]==targets,
            'PAIRED_MASS_ROWS')
    changed=hits=0
    for r in rows:
        keys=r['first_keys']
        require(r['producer'] in ('gbsa','gbsa_union') and r['group']==group and r['sink_once'] is False
                and digest(r['order_sha256']) and digest(r['pages_sha256'])
                and natural(r['keys']) and r['keys']<=r['position']+1
                and len(keys)==len(set(keys))==min(group,r['keys'])
                and all(natural(k) and k<=r['position'] for k in keys),'PAIRED_MASS_KEYS')
        if r['keys']<=group:
            require(r.get('skip')=='ONE_GROUP','PAIRED_MASS_SHORT')
            continue
        a,b,c=(_delta(r,k) for k in ('normal_to_native','replay_to_normal','replay_to_native'))
        require(r['heads']==site['operands']['heads'] and natural(r['denominator_heads'])
                and r['denominator_heads']<=r['heads'] and
                max(a['count'],b['count'],c['count'])<=r['heads']*site['operands']['head_dim'],
                'PAIRED_MASS_HEADS')
        if not b['count'] or not c['count']:
            require(r.get('skip')=='NO_REPLAY_DELTA','PAIRED_MASS_IDENTICAL')
            continue
        require('skip' not in r and r['denominator_heads']>0 and a['l1']<b['l1'],'PAIRED_MASS_REFERENCE')
        hits+=1
        changed+=c['count']
    require(p['changed_rows']==hits and p['changed']==changed and p['projected'] is bool(hits)
            and (p['reader'] in ('aten::mul','vllm::qwen4_exp_ascend_qsa_sigmoid_mul_')
                 if hits else p['reader'] is None),'PAIRED_MASS_GATE_READ')
    return hits,p['reader'],[r['producer'] for r in rows]


def proxy_samples(name,steps):
    """Describe only newly retained shard calls, never infer a physical kernel tile."""
    if name==DESTINATION_NAME:
        # residual() has checked the actual reader and both no-write flags.
        return dict(mechanism='private_residual_argument',retained_calls=len(steps),
                    producer_redirection_proven=False,kernel_address_error_proven=False)
    eligible=[r for s in steps for r in s['parts'] if 'skip' not in r]
    counts=[r['keys'] for r in eligible]
    return dict(mechanism='denominator_recompute_before_gate',retained_rows=len(counts),
                min_visible_keys=min(counts,default=None),max_visible_keys=max(counts,default=None),
                above_128_visible=sum(k>128 for k in counts),
                noninitial_prefix=sum(list(r['first_keys'])!=list(range(r['group'])) for r in eligible),
                physical_tile_crossing_proven=False,kernel_replay_proven=False)


def _member(name,rank,engine,capacity,report,prior,site):
    spec=CONTRACTS[name]
    axis=report['replica_axis']
    steps=axis['steps']
    require(report['first_failure'] is None and report['pins']>0 and not report['idle']
            and report['persistent_writes']==report['missing']==report['rejected']==0
            and natural(axis['engine']) and axis['engine']==engine and natural(axis['no_forward'])
            and natural(axis['dummy'])
            and report['mode']==spec.mode and report['gain']==spec.gain
            and report['role']==spec.role.key and report['reader']==spec.role.reader('q4')
            and site['rank']==rank,'PAIRED_ATTENTION_READER')
    samples=Samples(report,prior,capacity)
    start=samples.start
    order=[]
    positions={}
    old_keys=set()
    totals,producers,deliveries,skips=Counter(),Counter(),Counter(),Counter()
    routes,after=Counter(),Counter()
    hits=readers=changes=padding=0
    for j,s in enumerate(steps):
        keys,slots,lens,first=(s[k] for k in ('requests','slots','counts','first'))
        require(0<len(keys)==len(set(keys))==len(slots)==len(set(slots))==len(lens)==len(first)<=capacity
                and all(digest(k) for k in keys) and all(natural(i) and i<capacity for i in slots)
                and all(natural(n) and n for n in lens),'PAIRED_ATTENTION_SLOTS')
        for k,slot,n,offset in zip(keys,slots,lens,first,strict=True):
            prior_slot,following=positions.get(k,(slot,offset))
            require(natural(offset) and prior_slot==slot and
                    (following==offset or j in samples.gaps and following<offset),'PAIRED_ATTENTION_POS')
            positions[k]=(slot,offset+n)
        ext=s['extent']
        physical=ext['physical']
        n=sum(lens)
        width=len(site['dispatch']['group'])
        require(natural(physical) and physical in (n,((n+width-1)//width)*width)
                and ext==dict(valid=n,physical=physical,padding=physical-n)
                and s['receipt']['physical']==physical,'PAIRED_ATTENTION_PADDING')
        order.append((keys,slots,lens,first,physical))
        delta,reader,paths=(residual if name==DESTINATION_NAME else replay)(s,site)
        if j>=start:
            if reader:
                readers+=len(keys)
                padding+=physical-n
                deliveries[reader]+=1
            producers.update(paths)
            hits+=int(delta>0)
            if not delta:
                skips['NO_ELIGIBLE_REPLAY' if name==MASS_NAME else 'NO_OPERAND_CHANGE']+=1
        if j<start:
            old_keys.update(keys)
        else:
            require(old_keys.isdisjoint(keys),'PAIRED_ATTENTION_REUSED')
            totals.update(dict(zip(keys,lens)))
            changes+=delta
            routes.update(paths)
            if reader:
                after[reader]+=1
    unseen,changed=samples.counters(len(steps)-start,hits)
    other=samples.extra('readers',readers)
    extra_pad=samples.extra('padding',padding)
    none=samples.partition('skipped',skips,('NO_ELIGIBLE_REPLAY' if name==MASS_NAME else 'NO_OPERAND_CHANGE',))
    delivery=samples.partition('deliveries',deliveries,COMBINE if name==DESTINATION_NAME else
                               ('aten::mul','vllm::qwen4_exp_ascend_qsa_sigmoid_mul_'))
    live=unseen if name==DESTINATION_NAME else changed
    lo,hi=samples.bounds
    require(unseen==samples.hidden and sum(none.values())==unseen-changed
            and sum(delivery.values())==live and samples.minimum*live<=other<=capacity*live
            and extra_pad<=live*(len(site['dispatch']['group'])-1),'PAIRED_ATTENTION_COUNTERS')
    if name==MASS_NAME:
        remaining=samples.partition('producers',producers,('gbsa','gbsa_union'))
        require(changed<=sum(remaining.values())<=hi,'PAIRED_ATTENTION_PRODUCERS')
        routes.update(+remaining)
    after.update(+delivery)
    return (order,start,samples.signature),set(positions),totals,dict(rank=rank,changed=changes,
                omitted_hit_calls=changed,produced=dict(routes),**samples.evidence(),
                proxy=proxy_samples(name,steps[start:]),
                readers=dict(after),physical_rows=sum(s[-1] for s in order[start:]),
                valid_rows=sum(totals.values()),dummy=axis['dummy'],no_forward=axis['no_forward'])


def _layers(report,site,name):
    from .paired_roles import _points
    plan=site['dispatch']
    if len(plan.get('paths',()))<2:
        require('points' not in report,'PAIRED_ATTENTION_UNEXPECTED_LAYERS')
        return [report]
    entries=_points(report,plan,name)
    for key in (('deliveries','skipped','producers') if name==MASS_NAME else ('deliveries','skipped')):
        require(report[key]==dict(sum((Counter(e[key]) for e in entries),Counter())),
                'PAIRED_ATTENTION_LAYER_COUNTERS')
    field='parts' if name==MASS_NAME else 'producer'
    for entry in entries:
        for step in entry['replica_axis']['steps']:
            step[field]=step['receipt'][field]
    return entries


def summarize(owners,ids,name,reports,previous,sites):
    owners.verify_identities(ids)
    require(set(reports)==set(owners.members) and (previous is None or set(previous)==set(reports)),
            'PAIRED_ATTENTION_REPORTS')
    schedule_budget(ids,reports)
    from fault_injection.b3.service_layer_roles import unpack_points
    bound={}
    current={}
    old={}
    for rank,identity in zip(owners.members,ids,strict=True):
        s=sites[str(rank)]
        if len(s['dispatch'].get('paths',()))<2:
            bound[rank]=[s]
        else:
            bound[rank]=[dict(point,rank=rank) for point in
                         unpack_points(s,CONTRACTS[name].role,identity['runtime']['text_type'])]
        current[rank]=_layers(reports[rank],s,name)
        if previous:
            old[rank]=_layers(previous[rank],s,name)
    paths=[p['site'] for p in bound[owners.members[0]]]
    require(all([p['site'] for p in points]==paths for points in bound.values()),'PAIRED_ATTENTION_SITES')
    by_site=[_one(owners,ids,name,{r:v[i] for r,v in current.items()},
                  {r:v[i] for r,v in old.items()} if old else None,
                  {str(r):v[i] for r,v in bound.items()}) for i in range(len(paths))]
    if len(paths)==1:
        return by_site[0]
    result=[]
    for group in zip(*by_site,strict=True):
        counts=[list(col) for col in zip(*(g['changed_by_shard'] for g in group),strict=True)]
        result.append(dict(group[0],sites=paths,reads_by_shard_and_site=counts,
                           shards_by_site=[g['shards'] for g in group],
                           changed_by_shard=list(map(sum,counts)),
                           changed_and_read=all(g['changed_and_read'] for g in group)))
        result[-1].pop('shards')
    return result


def _one(owners,ids,name,reports,previous,sites):
    owners.verify_identities(ids)
    require(name in (DESTINATION_NAME,MASS_NAME) and set(reports)==set(owners.members)
            and (previous is None or set(previous)==set(reports)),'PAIRED_ATTENTION_REPORTS')
    groups=[]
    claimed=set()
    for engine,team in enumerate(owners.tp):
        schedule=None
        shards=[]
        for rank in team:
            order,requests,totals,receipt=_member(name,rank,engine,ids[0]['runtime']['capacity'],
                    reports[rank],previous[rank] if previous else None,sites[str(rank)])
            require(schedule is None or schedule==order,'PAIRED_ATTENTION_TP')
            schedule=order
            shards.append(receipt)
        require(claimed.isdisjoint(requests),'PAIRED_ATTENTION_DP')
        claimed.update(requests)
        steps,start,_=schedule
        changes=[s['changed'] for s in shards]
        groups.append(dict(engine=engine,members=list(team),unique=len(totals),scheduled=sorted(totals.values()),
                    batches=[len(t[0]) for t in steps[start:]],changed_by_shard=changes,shards=shards,
                    **{k:shards[0][k] for k in ('completed_steps','retained_steps','omitted_total',
                                                 'wave_steps','schedule_omitted','full_replay')},
                    changed_and_read=any(changes) or any(s['omitted_hit_calls'] for s in shards),
                    boundary_reads=0))
    return groups
