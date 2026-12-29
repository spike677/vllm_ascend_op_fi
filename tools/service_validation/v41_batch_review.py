"""Reconstruct a sealed V1 development run from actual request and QMM axes."""
from collections import Counter, defaultdict
import hashlib
import json

from .dedicated_review import require


def _schedule(report, dispatch, responses, work, previous, *, schema, field, layers):
    """Review complete prefills and their following decode rows, with no prefix reuse."""
    from fault_injection.b3.service_v41_rows import SOURCES
    from fault_injection.b3.service_nonfinite_shared import REPLAY, REPLAY_SHA

    plan=dispatch['replay']
    layer_count=dispatch['layers'] if schema=='v1_routed_suffix.1' else len(dispatch['readers'])
    require(dispatch.get('batch_axis')==schema and plan
            and plan['sources']=={**SOURCES,REPLAY:REPLAY_SHA}
            and 0<plan['start']<layer_count and plan['window']>0,'BATCH_REPLAY')
    axis=report['batch_axis']
    steps=axis['steps']
    require(axis['truncated'] is False and len(previous)<len(steps)<=64
            and steps[:len(previous)]==previous,'BATCH_HISTORY')
    seen={key for step in previous for key in step['keys']}
    timeline=defaultdict(list)
    counters=Counter()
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
        for layer in layers:
            compacted=before!=after and layer>=plan['start']
            valid=sum(after if compacted else before)
            group='compacted' if compacted else 'full'
            counters[group+'_reads']+=1
            counters[group+'_rows']+=valid
            if compacted:
                counters['excluded_rows']+=sum(before)-valid
        schedule.append([ids,before,after])
    expected=Counter()
    for req in responses:
        usage=req['response']['usage']
        expected[(usage['prompt_tokens'],)+(1,)*(usage['completion_tokens']-1)]+=1
    require(Counter(map(tuple,timeline.values()))==expected
            and sum(map(len,timeline.values()))==work['forwards']
            and excluded==work['excluded'],'BATCH_REQUESTS')
    require(report[field]==dict(counts=dict(counters),sample=sample),'BATCH_TOTALS')
    digest=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()
    actual=dict(work,forwards=len(steps),compacted=counters['compacted_steps'])
    return actual, dict(report[field],requests=len(timeline),schedule_sha256=digest,
                        members=dict(Counter(str(len(s['keys'])) for s in steps)))


def batch_axis(report, dispatch, responses, work, previous, shared):
    plan=dispatch['replay']
    keys={row[k]:row['layer_idx'] for row in dispatch['readers']
          for k in ('weight','index_weight') if k in row}
    result=_schedule(report,dispatch,responses,work,previous,schema='v1_request_suffix.1',
                     field='query_axis',layers=keys.values())
    stats={name:Counter() for name in ('physical_reads','valid_rows','changed_rows','multi_reads',
                                      'multi_changed_rows','producer_members')}
    for step in report['batch_axis']['steps']:
        before,after=step['scheduled'],step['retained']
        n=len(before)
        require(set(step['reads'])==set(keys),'BATCH_READERS')
        for path,layer in keys.items():
            compacted=before!=after and layer>=plan['start']
            valid,changed=step['reads'][path]
            require(type(valid) is type(changed) is int and 0<=changed<=valid
                    and valid==sum(after if compacted else before)
                    and (not shared or n>1 or changed==0),'BATCH_READ_RANGE')
            stats['physical_reads'][path]+=1
            stats['valid_rows'][path]+=valid
            stats['changed_rows'][path]+=changed
            if n>1:
                stats['multi_reads'][path]+=1
                stats['multi_changed_rows'][path]+=changed
            stats['producer_members'][str(n)]+=1
    require(all(report[name]==dict(values) for name,values in stats.items())
            and report['physical_rows']==report['valid_rows'],'BATCH_TOTALS')
    return result


def shared_axis(report,dispatch,responses,work,previous,mode):
    """Count physical occurrences after replay, including two reads of one layer."""
    plan=dispatch['replay']
    layers=dispatch['geometry']['layers']
    actual,axis=_schedule(report,dispatch,responses,work,previous,schema='v1_shared_suffix.1',
                          field='axis',layers=layers)
    calls,rows,changes=Counter(),Counter(),Counter()
    adjacent=skips=hits=cohorts=effective=0
    first={}
    for step in report['batch_axis']['steps']:
        before,after=step['scheduled'],step['retained']
        n=len(before)
        require(len(step['reads'])==len(layers),'SHARED_BATCH_LAYERS')
        for layer,call in zip(layers,step['reads'],strict=True):
            logical,physical,route,valid,pairs,delta,parts=call
            compact=step['compacted'] and layer>=plan['start']
            axis_rows=after if compact else before
            require(logical==layer and type(physical) is int and physical in layers
                    and ((route=='direct' and physical==layer) or
                         (route=='replay_cursor' and compact and physical==layer-plan['start']))
                    and valid==sum(axis_rows) and pairs==sum(x>=2 for x in axis_rows)
                    and set(delta)==set(dispatch['affected']),'SHARED_BATCH_MAP')
            route_key=f'{layer}/{physical}/{route}'
            calls[route_key]+=1
            rows[route_key]+=valid
            first.setdefault(route_key,call)
            if mode=='shared_int8':
                require(isinstance(parts,list) and len(parts)==2
                        and all(type(x) is int and 0<=x<=valid for x in parts)
                        and max(parts)<=delta['gate']<=min(valid,sum(parts)),'SHARED_BATCH_FIELDS')
                if n==1:
                    require(not delta['gate'],'SHARED_BATCH_SINGLE')
                    skips+=1
                else:
                    cohorts+=1
                    effective+=int(min(parts)>0)
            else:
                require(parts is None,'SHARED_BATCH_MODE')
            for side,count in delta.items():
                require(type(count) is int and 0<=count<=(pairs if mode=='previous' else valid),
                        'SHARED_BATCH_CHANGE')
                adjacent+=pairs
                hits+=int(count>0)
                changes[dispatch['readers'][physical][side]]+=count
    ev=report['events']
    require(dict(rows)==report['shared_rows'] and dict(calls)==report['shared_calls']
            and dict(changes)==report['changed_rows'] and hits==ev['changed_reads']
            and ev.get('NOT_CO_SCHEDULED',0)==skips
            and (mode!='previous' or ev['eligible_pairs']==adjacent),'SHARED_BATCH_COUNTS')
    for path,call in first.items():
        r=report['first_shared'][path]
        require([r['logical'],r['physical'],r['mapping'],r['valid'],r['adjacent'],
                 r['changed'],r.get('shared_counts')]==call,'SHARED_BATCH_SAMPLE')
    return actual,axis,dict(single_skips=skips,eligible=cohorts,both_fields_changed=effective)

def direct_selection(profile, contracts):
    """Allow only the sealed exercise, never infer a subset from successes."""
    if 'exercise' not in profile:
        return contracts
    from tools.service_validation.visual_cases import direct_targets
    require(profile['model']==('q4' if profile['protocol'] in ('q4-ep-stack','q4-dp-queries') else 'v41')
            and type(profile['exercise']) is str,'DIRECT_TASK')
    order=direct_targets(profile['protocol'],[x['name'] for x in contracts],profile['exercise'])
    items={x['name']:x for x in contracts}
    return [items[k] for k in order]


def check_direct(doc,inputs,contracts,*,routed=False):
    from tools.service_validation.visual_cases import direct_request,ep_shared_samples,routed_samples
    require(len(inputs)==7 and len({tuple(v['ids']) for v in inputs})==7,'DIRECT_PREFLIGHT')
    for i,row in enumerate(inputs):
        raw=json.dumps(direct_request(i),sort_keys=True).encode()
        require(hashlib.sha256(raw).hexdigest()==row['input_sha256']
                and 2<=len(row['ids'])<=128 and all(type(k) is int and k>=0 for k in row['ids']),
                'DIRECT_INPUTS')
    trials=routed_samples() if routed else ep_shared_samples()
    sets={'base':trials[0],'restored':trials[0],**{'wave-'+str(i):v for i,v in enumerate(trials)}}
    for contract in contracts:
        for program in ('dcat','cfe'):
            label=program+'-'+contract['public'].split('.')[-1]+'-'
            for suffix,indices in sets.items():
                batch=doc(label+suffix)
                require([r['index'] for r in batch]==indices,'DIRECT_RESPONSE_ORDER')
                for r in batch:
                    ref=inputs[r['index']]
                    body=r['response']
                    require(r['input_sha256']==ref['input_sha256']
                            and body['prompt_token_ids']==ref['ids']
                            and body['usage']['prompt_tokens']==len(ref['ids']),'DIRECT_PROMPT')
