"""Reconstruct a sealed V1 development run from actual request and QMM axes."""
from collections import Counter, defaultdict
import hashlib
import json

from .dedicated_review import require


def batch_axis(report, dispatch, responses, work, previous, shared):
    """Review complete prefills and their following decode rows, with no prefix reuse."""
    from fault_injection.b3.service_v41_rows import SOURCES
    from fault_injection.b3.service_nonfinite_shared import REPLAY, REPLAY_SHA

    plan=dispatch['replay']
    require(dispatch.get('batch_axis')=='v1_request_suffix.1' and plan
            and plan['sources']=={**SOURCES,REPLAY:REPLAY_SHA}
            and 0<plan['start']<len(dispatch['readers']) and plan['window']>0,'BATCH_REPLAY')
    keys={row[k]:row['layer_idx'] for row in dispatch['readers']
          for k in ('weight','index_weight') if k in row}
    axis=report['batch_axis']
    steps=axis['steps']
    require(axis['truncated'] is False and len(previous)<len(steps)<=64
            and steps[:len(previous)]==previous,'BATCH_HISTORY')
    seen={key for step in previous for key in step['keys']}
    timeline=defaultdict(list)
    counters=Counter()
    stats={name:Counter() for name in ('physical_reads','valid_rows','changed_rows','multi_reads',
                                      'multi_changed_rows','producer_members')}
    schedule=[]
    sample=None
    excluded=0
    for i,step in enumerate(steps):
        ids,before,after=step['keys'],step['scheduled'],step['retained']
        n=len(ids)
        require(0<n<=8 and n==len(set(ids))==len(before)==len(after)
                and all(isinstance(k,str) and len(k)==64 and set(k)<=set('0123456789abcdef')
                        for k in ids) and (i<len(previous) or not seen.intersection(ids))
                and all(type(x) is int and x>0 for x in before+after) and sum(before)<=2048,
                'BATCH_ORDER')
        for key,x in zip(ids,before,strict=True):
            timeline[key].append(x)
        require(after==[min(x,plan['window']) for x in before]
                and step['compacted'] is (before!=after),'BATCH_RETAINED')
        if before!=after:
            excluded+=sum(before)-sum(after)
            counters['compacted_steps']+=1
            if sample is None:
                suffixes=[]
                start=0
                for length,kept in zip(before,after,strict=True):
                    suffixes.append([length,start,start+kept])
                    start+=kept
                sample=dict(layer=plan['start'],scheduled=sum(before),retained=sum(after),suffixes=suffixes)
        require(set(step['reads'])==set(keys),'BATCH_READERS')
        for path,layer in keys.items():
            compacted=before!=after and layer>=plan['start']
            valid,changed=step['reads'][path]
            require(type(valid) is type(changed) is int and 0<=changed<=valid
                    and valid==sum(after if compacted else before)
                    and (not shared or n>1 or changed==0),'BATCH_READ_RANGE')
            group='compacted' if compacted else 'full'
            counters[group+'_reads']+=1
            counters[group+'_rows']+=valid
            if compacted:
                counters['excluded_rows']+=sum(before)-valid
            stats['physical_reads'][path]+=1
            stats['valid_rows'][path]+=valid
            stats['changed_rows'][path]+=changed
            if n>1:
                stats['multi_reads'][path]+=1
                stats['multi_changed_rows'][path]+=changed
            stats['producer_members'][str(n)]+=1
        schedule.append([ids,before,after])
    expected=Counter()
    for req in responses:
        usage=req['response']['usage']
        expected[(usage['prompt_tokens'],)+(1,)*(usage['completion_tokens']-1)]+=1
    require(Counter(map(tuple,timeline.values()))==expected
            and sum(map(len,timeline.values()))==work['forwards']
            and excluded==work['excluded'],'BATCH_REQUESTS')
    require(report['query_axis']==dict(counts=dict(counters),sample=sample)
            and all(report[name]==dict(values) for name,values in stats.items())
            and report['physical_rows']==report['valid_rows'],'BATCH_TOTALS')
    digest=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()
    actual=dict(work,forwards=len(steps),compacted=counters['compacted_steps'])
    return actual, dict(report['query_axis'],requests=len(timeline),schedule_sha256=digest,
                        members=dict(Counter(str(len(s['keys'])) for s in steps)))
