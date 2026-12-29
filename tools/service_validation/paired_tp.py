"""Audit the service once, then verify actual operand/reader pairs within each TP team."""
from collections import Counter
import math

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import TP_NAME
from .dedicated_review import require
from .paired_text import natural, digest
from .paired_samples import schedule_budget
from .tp_reference import as_float, f32, scalar, step_value
from .tp_replica_review import step_result, trace


def _word(x):
    return type(x) is int and -32768 <= x <= 32767 and math.isfinite(as_float(x))


def source_reference(event, extent, width):
    """Recompute each rank's scale from both peaks including the transmitted tail."""
    s = event['source_sample']
    v,p = extent['valid'],extent['padding']
    n = extent['physical']*width
    require(s['valid']==v and s['padding']==p and natural(s['valid_changed'])
            and natural(s['padding_changed']) and s['valid_changed']<=v*width
            and s['padding_changed']<=p*width and
            s['valid_changed']+s['padding_changed']==event['changed'], 'SUM_DOMAIN')
    scale = step_value(event['scale_bits'])
    def peak(part, lo, hi):
        if lo==hi:
            require(part is None, 'SUM_UNEXPECTED_PEAK')
            return 0.0
        require(part is not None and natural(part['index']) and lo<=part['index']<hi
                and _word(part['word']) and _word(part['send'])
                and scalar(part['word'],scale)==part['send'], 'SUM_PEAK')
        return abs(as_float(part['word']))
    a=peak(s['valid_peak'],0,v*width)
    b=peak(s['padding_peak'],v*width,n)
    require(f32(max(a,b)/127)==scale and len(s['words'])==64, 'SUM_SCALE')
    changed = Counter()
    for i,(raw,send) in enumerate(zip(s['words'],event['send']['words'],strict=True)):
        j=i*(n-1)//63
        valid=j<v*width
        point=s['valid_peak' if valid else 'padding_peak']
        require(_word(raw) and abs(as_float(raw))<=(a if valid else b)
                and (j!=point['index'] or raw==point['word'])
                and scalar(raw,scale)==send, 'SUM_SOURCE_WORD')
        changed[valid]+=int(raw!=send)
    require(changed[True]<=s['valid_changed'] and changed[False]<=s['padding_changed'],
            'SUM_SAMPLE_CHANGED')
    return b>a


def _member(report,old,engine,team,index,site,capacity):
    d=site['dispatch']
    require(d['group']==list(team) and site['rank']==team[index] and d['model']=='q4', 'SUM_SITE')
    events=trace(report,list(team),index,d['group_name'],'q4',paired=True)
    from hashlib import sha256
    axis=report['replica_axis']
    steps=axis['steps']
    total=report['steps']
    require(axis['engine']==engine and natural(axis['omitted']) and len(steps)+axis['omitted']==total
            and len(steps)<=96 and natural(axis['dummy']) and natural(axis['no_forward'])
            and digest(report['digest']) and digest(report['membership_sha256'])
            and natural(report['padding']) and not report['rejected'],'SUM_STEP_COUNT')
    start=0
    hits=report['attempts']['hits']
    if old:
        prior=old['replica_axis']
        start=old['steps']
        hits-=old['attempts']['hits']
        require(0<=hits<=total-start and events[:len(old['receipts'])]==old['receipts']
                and steps[:len(prior['steps'])]==prior['steps'] and axis['omitted']>=prior['omitted']
                and axis['dummy']>=prior['dummy'] and axis['no_forward']>=prior['no_forward']
                and report['changed_elements']>=old['changed_elements']+hits
                and report['padding']>=old['padding']
                and (total!=start or all(report[k]==old[k] for k in
                     ('digest','membership_sha256','padding','changed_elements'))),'SUM_STEP_PREFIX')
    schedule=[]
    claimed=set()
    fresh=Counter()
    changed=pad_changes=padding=pad_scales=0
    width=site['operands']['output_width']
    # Numeric samples and schedule edges have independent budgets. A full
    # edge budget may skip a large step and still admit a later smaller one.
    sources={i:e['request'] for i,e in enumerate(events,1)}
    results={i:e['received']['sha256'] for i,e in enumerate(events,1)}
    seen=set()
    last=edges=0
    for step in steps:
        keys,slots,lens=(step[k] for k in ('requests','slots','counts'))
        proof=step['receipt']
        number=proof['step']
        require(natural(number) and last<number<=total and digest(proof['source']) and digest(proof['result'])
                and (number==last+1 or edges+capacity>512) and edges+len(keys)<=512,
                'SUM_STEP_ORDER')
        last=number
        edges+=len(keys)
        require(0<len(keys)==len(set(keys))==len(slots)==len(set(slots))==len(lens)<=capacity
                and all(digest(k) for k in keys) and all(natural(i) and i<capacity for i in slots)
                and all(natural(n) and n for n in lens),'SUM_SCHEDULE')
        valid=sum(lens)
        extent=step['extent']
        physical=extent['physical']
        shape=dict(requests=keys,slots=slots,counts=lens,extent=extent)
        request=fingerprint(dict(shape,site=site['site']) if d.get('interface')=='tp.sum.1' else shape)
        require(natural(physical) and physical in (valid,((valid+len(team)-1)//len(team))*len(team))
                and extent==dict(valid=valid,physical=physical,padding=physical-valid),'SUM_CALL')
        if number<=len(events):
            event=events[number-1]
            require(physical==event['rows'] and event['request']==request and event['members']==len(keys)
                    and event['source_sample']['valid']==valid and proof==dict(
                        step=number,source=event['source'],result=event['received']['sha256']),'SUM_CALL')
        sources[number]=request
        results[number]=proof['result']
        seen.add(number)
        schedule.append(dict(shape,number=number,result=proof['result']))
        padding+=physical-valid
        if number<=start:
            claimed.update(keys)
        else:
            require(claimed.isdisjoint(keys),'SUM_OLD_REQUEST')
            fresh.update(dict(zip(keys,lens)))
    require(last==total or len(steps)==96 or edges+capacity>512,'SUM_EARLY_OMISSION')
    for number,event in enumerate(events,1):
        sample=event['source_sample']
        extent=dict(valid=sample['valid'],physical=event['rows'],padding=sample['padding'])
        require(event['step']==number and natural(sample['valid']) and sample['valid']
                and natural(sample['padding']) and sample['padding']<len(team)
                and event['rows']==sample['valid']+sample['padding'],'SUM_SAMPLE_ROWS')
        if number not in seen:
            padding+=sample['padding']
        from_padding=source_reference(event,extent,width)
        if number>start:
            changed+=sample['valid_changed']
            pad_changes+=sample['padding_changed']
            pad_scales+=int(from_padding)
    missing=total-len(sources)
    require(0<=report['padding']-padding<=missing*(len(team)-1),'SUM_PADDING')
    if not missing:
        for field,parts in [('membership_sha256',sources),('digest',results)]:
            require(report[field]==sha256(''.join(parts[i] for i in range(1,total+1)).encode()).hexdigest(),
                    'SUM_TRACE')
    detail_count=max(0,len(events)-start)
    covered=sum(s['number']>start for s in schedule)
    return (schedule,start,total,report['membership_sha256'],report['digest']),claimed.union(fresh),fresh,dict(
            rank=team[index],changed=changed,hit_steps=hits,completed=total-start,
            detail_omitted=total-start-detail_count,schedule_omitted=total-start-covered,
            trace_recomputed=not missing,padding_changes=pad_changes,padding_drives_scale=pad_scales,
            valid_rows=sum(fresh.values()),physical_rows=sum(s['extent']['physical'] for s in schedule
                                                            if s['number']>start),
            dummy=axis['dummy'],no_forward=axis['no_forward'])


def _split(report,plan):
    from .paired_roles import _points
    entries=_points(report,plan,TP_NAME)
    require(report['monitor_active'] is True and report['native_proven'] is False
            and report['pins']>0 and report['idle'] is False
            and all(report[k]==sum(e[k] for e in entries) for k in
                    ('sums','refusals','changed_elements','unchanged_sources'))
            and all(e['steps']==report['steps'] and e['mode']==report['mode']
                    and e['gain']==report['gain'] for e in entries),'SUM_LAYER_COUNTS')
    for e in entries:
        for step in e['replica_axis']['steps']:
            step['receipt']={k:v for k,v in step['receipt'].items() if k not in ('physical','point')}
    return entries


def summarize(owners,ids,name,reports,previous,sites):
    from fault_injection.b3.service_catalogue import CONTRACTS
    from fault_injection.b3.service_layer_roles import unpack_points
    owners.verify_identities(ids)
    require(name==TP_NAME and set(reports)==set(owners.members)
            and (previous is None or set(previous)==set(reports))
            and set(sites)==set(map(str,reports)), 'SUM_ROSTER')
    schedule_budget(ids,reports)
    if previous:
        # A wave prefix is evidence in its own right, including unsampled counters.
        summarize(owners,ids,name,previous,None,sites)
    paths=sites[str(owners.members[0])]['dispatch'].get('paths',[])
    require(all(s['dispatch'].get('paths',[])==paths for s in sites.values()),'SUM_LAYER_SCOPE')
    if len(paths)<2:
        require(all('points' not in v for v in reports.values()),'SUM_LAYER_SCOPE')
        return _one(owners,ids,name,reports,previous,sites)
    bound={}
    now={}
    prior={}
    for rank,x in zip(owners.members,ids,strict=True):
        site=sites[str(rank)]
        bound[rank]=[dict(s,rank=rank) for s in unpack_points(
            site,CONTRACTS[name].role,x['runtime']['text_type'])]
        now[rank]=_split(reports[rank],site['dispatch'])
        if previous:
            prior[rank]=_split(previous[rank],site['dispatch'])
    results=[_one(owners,ids,name,{r:rows[i] for r,rows in now.items()},
                  {r:rows[i] for r,rows in prior.items()} if prior else None,
                  {str(r):row[i] for r,row in bound.items()}) for i in range(len(paths))]
    groups=[]
    for layers in zip(*results,strict=True):
        counts=[list(c) for c in zip(*(g['changed_by_shard'] for g in layers),strict=True)]
        common={k:v for k,v in layers[0].items() if k not in ('shards','framework_sum')}
        groups.append(dict(common,sites=paths,reads_by_shard_and_site=counts,
                           shards_by_site=[g['shards'] for g in layers],
                           framework_sum_by_site=[g['framework_sum'] for g in layers],
                           changed_by_shard=list(map(sum,counts)),
                           changed_and_read=all(g['changed_and_read'] for g in layers)))
    return groups


def _one(owners,ids,name,reports,previous,sites):
    owners.verify_identities(ids)
    require(name==TP_NAME and set(reports)==set(owners.members)
            and (previous is None or set(previous)==set(reports)), 'SUM_ROSTER')
    groups=[]
    claimed=set()
    for engine,team in enumerate(owners.tp):
        order=None
        shards=[]
        for index,rank in enumerate(team):
            local,requests,totals,info=_member(reports[rank],previous[rank] if previous else None,
                    engine,team,index,sites[str(rank)],ids[0]['runtime']['capacity'])
            require(order is None or order==local,'SUM_TP_SCHEDULE')
            order=local
            shards.append(info)
        require(claimed.isdisjoint(requests),'SUM_DP_DUPLICATE')
        claimed.update(requests)
        schedule,start,total,_,_=order
        steps=[step_result([reports[r]['receipts'][j] for r in team],'q4',j+1)
               for j in range(start,len(reports[team[0]]['receipts']))]
        changes=[item['hit_steps'] for item in shards]
        groups.append(dict(engine=engine,members=list(team),unique=len(totals),scheduled=sorted(totals.values()),
                    batches=[len(s['counts']) for s in schedule if s['number']>start],
                    completed=total-start,completed_total=total,
                    retained_total=len(reports[team[0]]['receipts']),
                    omitted_total=total-len(reports[team[0]]['receipts']),
                    detail_omitted=shards[0]['detail_omitted'],
                    schedule_omitted=shards[0]['schedule_omitted'],
                    full_replay=total<=32 and len(schedule)==total,
                    changed_unit='valid_changed_steps_per_site',changed_by_shard=changes,
                    changed_and_read=any(changes),shards=shards,boundary_reads=0,
                    framework_sum=steps,native_proven=False))
    return groups
