"""Join real business rows to shared-MLP slices, HC reads and categorical counters."""
from collections import Counter, defaultdict

from fault_injection.b3.service_catalogue import CONTRACTS,GATE_NAME,MLP_NAME,SAMPLING_NAME
from .dedicated_review import require
from .paired_text import digest,natural
from .paired_samples import Samples, growth, difference, schedule_budget


def _counter(step,period,states,collisions,totals,gap=False):
    n=len(step['requests'])
    valid,selected,random=step['valid'],step['selected'],step['random']
    require(all(len(step[k])==n for k in ('random','seeds','positions','used','tokens'))
            and all(type(b) is bool for b in random)
            and all(natural(i) and i<n for i in valid) and valid==sorted(set(valid))
            and selected==[i for i in valid if random[i]],'CDF_SELECTION')
    changed=0
    for i,key in enumerate(step['requests']):
        slot=step['slots'][i]
        position,used=step['positions'][i],step['used'][i]
        seed,token=step['seeds'][i],step['tokens'][i]
        count=step['counts'][i]
        require(natural(position) and natural(used) and
                (natural(token) if i in valid else token is None) and
                (digest(seed) if i in selected else seed is None) and
                used==(position%period if i in selected else position),'CDF_OPERAND')
        if key not in states:
            states[key]=dict(slot=slot,seen={},tokens=[],positions=[],first=position-count+1,seed=None)
        s=states[key]
        require(slot==s['slot'] and s['first']>=0 and ('last' not in s or
                s['last']+count==position or gap and s['last']+count<position),'CDF_SEQUENCE')
        s['last']=position
        if i in valid:
            s['tokens'].append(token)
            s['positions'].append(position)
        if i in selected:
            require(s['seed'] in (None,seed),'CDF_SEED')
            s['seed']=seed
            seen=s['seen']
            if used in seen and seen[used]!=position:
                collisions.add(key)
            seen[used]=position
            changed+=int(position!=used)
    totals.update(valid=len(valid),eligible=len(selected),greedy=len(valid)-len(selected),
                  discarded=n-len(valid),changed=changed,mixed=int(0<len(selected)<len(valid)))
    return changed,len(selected),n-len(valid)


def _shared(step,dispatch,index,width,totals):
    proof=step['receipt']
    total,physical=proof['total'],proof['physical']
    split=dispatch['layout']=='SHARED_EXPERT_DATA_PARALLEL_ONLY'
    real=sum(step['counts'])
    require(natural(physical) and natural(total) and total>=real and
            physical==((total+width-1)//width if split else total)
            and proof['reader']=='npu_swiglu' and proof['down'] is True and
            proof['returned'] is split and proof['width']*2==dispatch['gate_up_width'],'LOCAL_GATE_DOWN')
    if 'physical' in step:
        require(proof.get('gathered')==(physical*width if split else None),'LOCAL_GATE_GATHER')
    start=index*physical if split else 0
    lengths=[min(physical,max(0,real-(i*physical if split else 0))) for i in range(width)]
    valid=lengths[index]
    offset=pieces=0
    for count in step['counts']:
        pieces+=int(max(start,offset)<min(start+physical,offset+count))
        offset+=count
    require(proof['offset']==start and proof['valid']==valid and proof['pieces']==pieces and
            natural(proof['changed']) and proof['changed']<=valid,'LOCAL_GATE_SLICE')
    totals['expected']=[a+b for a,b in zip(totals['expected'],lengths,strict=True)]
    for key,value in (('valid',valid),('changed',proof['changed']),('parts',pieces),('empty',int(not pieces))):
        totals[key]+=value
    return proof['changed'],pieces,physical-valid


def _mlp(step,period,positions,gap=False):
    proof=step['receipt']
    valid=sum(step['counts'])
    selected=0
    for key,start,n in zip(step['requests'],proof['first'],step['counts'],strict=True):
        require(natural(start) and (positions.get(key,start)==start or gap and positions.get(key,start)<start),'LOCAL_MLP_POSITION')
        positions[key]=start+n
        selected+=len(range(start+(-start)%period,start+n,period))
    require(natural(proof['physical']) and proof['physical']>=valid and
            proof['reader'] in ('combine','combine_and_mix') and
            proof['valid']==valid and proof['selected']==selected and
            natural(proof['changed']) and proof['changed']<=selected,'LOCAL_MLP_MASK')
    return proof['changed'],len(step['counts']),proof['physical']-valid


def _points(report,plan,name):
    from fault_injection.b3.environment import fingerprint
    paths=plan['paths']
    entries=report.get('points')
    require(entries and [e['site'] for e in entries]==paths and report['first_failure'] is None
            and report['membership_sha256']==fingerprint([e['membership_sha256'] for e in entries]),
            'LOCAL_LAYER_SCOPE')
    require(all(report[k]==sum(e[k] for e in entries) for k in ('readers','padding')) and
            report['attempts']==dict(sum_counts(entries)),'LOCAL_LAYER_TOTALS')
    axis=report['replica_axis']
    columns=[[] for _ in paths]
    for step in axis['steps']:
        physical=step['extent']['physical'] if 'extent' in step else step['physical']
        require(len(step['receipt'])==len(paths) and natural(physical),'LOCAL_LAYER_AXES')
        for i,(col,proof) in enumerate(zip(columns,step['receipt'],strict=True)):
            require(proof['point']==i and physical==proof['total' if name==GATE_NAME else 'physical'],
                    'LOCAL_LAYER_ORDER')
            if name==MLP_NAME:
                require(proof['first']==step['receipt'][0]['first'],'LOCAL_MLP_AXIS')
            if name==MLP_NAME and i==len(columns)-1:
                require(proof['reader']=='combine_and_mix','LOCAL_MLP_TERMINAL')
            col.append(dict(step,receipt=proof))
    return [dict(report,**p,replica_axis=dict(axis,steps=col))
            for p,col in zip(entries,columns,strict=True)]


def sum_counts(entries):
    result=Counter()
    for p in entries:
        result.update(p['attempts'])
    return result


def summarize(owners,identities,name,reports,previous,sites):
    schedule_budget(identities,reports)
    plan=sites[str(owners.members[0])]['dispatch']
    paths=plan.get('paths',[])
    if name==SAMPLING_NAME or len(paths)<2:
        require(not any('points' in r for r in reports.values()),'LOCAL_READER_SCOPE')
        return _one(owners,identities,name,reports,previous,sites)
    owners.verify_identities(identities)
    require(set(reports)==set(owners.members) and (previous is None or set(previous)==set(reports)),
            'LOCAL_WORKERS')
    dispatch=(plan,*plan['additional'])
    require(len(paths)==len(dispatch) and all(sites[str(r)]['dispatch']==plan for r in owners.members),
            'LOCAL_LAYER_BINDINGS')
    if previous:
        for rank,x in reports.items():
            before=previous[rank]['replica_axis']['steps']
            require(x['replica_axis']['steps'][:len(before)]==before,'LOCAL_STEP_HISTORY')
    current={r:_points(x,plan,name) for r,x in reports.items()}
    old={r:_points(x,plan,name) for r,x in previous.items()} if previous else {}
    by_site=[]
    for i,d in enumerate(dispatch):
        by_site.append(_one(owners,identities,name,{r:x[i] for r,x in current.items()},
                            {r:x[i] for r,x in old.items()} if old else None,
                            {r:dict(s,dispatch=d) for r,s in sites.items()}))
    result=[]
    for group in zip(*by_site,strict=True):
        counts=[list(row) for row in zip(*(g['changed_by_shard'] for g in group),strict=True)]
        result.append(dict(group[0],changed_by_shard=list(map(sum,counts)),
                           changed_and_read=all(g['changed_and_read'] for g in group),
                           reads_by_shard_and_site=counts,sites=paths))
    return result


def _local_tail(samples,name,spec,index,gate,totals,reads,padding,hits):
    x,old=samples.report,samples.prior
    missing,hit=samples.counters(samples.added-samples.hidden,hits)
    rows=samples.extra('readers',reads)
    pad=samples.extra('padding',padding)
    lo,hi=samples.bounds
    require(missing==samples.hidden and (missing or not pad),'LOCAL_COUNTERS')
    if name==GATE_NAME:
        current=x['gate']
        prev=old.get('gate',{})
        width=len(gate['expected'])
        v=[growth(growth(m,n),k) for m,n,k in zip(current['expected'],prev.get('expected',[0]*width),
                                                  gate['expected'],strict=True)]
        remain=difference(current,prev,gate.keys()-{'expected'},gate)
        filled=missing-remain['empty']
        split=x.get('layout')=='SHARED_EXPERT_DATA_PARALLEL_ONLY'
        require(set(current)==set(gate) and remain['parts']==rows and
                remain['valid']==v[index] and filled<=rows<=min(hi,filled*samples.capacity,v[index])
                and hit<=min(filled,remain['changed']) and remain['changed']<=v[index]
                and bool(hit)==bool(remain['changed'])
                and (not missing and not any(v) or missing and sum(v)>=lo and
                     (v[0]>=missing and v==sorted(v,reverse=True) if split else len(set(v))==1)),
                'LOCAL_GATE_TOTALS')
        return remain['changed'],hit,(current['expected'],v[index]+pad)
    if name==SAMPLING_NAME:
        p=x['sampling']
        left=difference(p,old.get('sampling',{}),totals,totals)
        require(p==dict({k:p[k] for k in totals},operation=spec.mode,version=spec.version)
                and rows==left['eligible'] and pad==left['discarded']
                and left['valid']==rows+left['greedy'] and lo<=left['valid']+pad<=hi
                and left['mixed']<=min(rows,left['greedy'],missing)
                and hit<=left['changed']<=min(rows,hit*samples.capacity),'CDF_TOTALS')
        return left['changed'],hit,p
    require(lo<=rows<=hi,'LOCAL_MLP_READS')
    # MLP exposes hit calls, not a changed-row total for the unseen suffix.
    return 0,hit,(rows,pad,hit)


def _one(owners,identities,name,reports,previous,sites):
    owners.verify_identities(identities)
    require(set(reports)==set(owners.members) and (previous is None or set(previous)==set(reports)),
            'LOCAL_WORKERS')
    spec=CONTRACTS[name]
    capacity=identities[0]['runtime']['capacity']
    groups=[]
    claimed=set()
    for engine,team in enumerate(owners.tp):
        copies=None
        changes=[]
        unseen_hits=[]
        for index,rank in enumerate(team):
            x=reports[rank]
            if name==GATE_NAME and 'points' in x:
                site=sites[str(rank)]['dispatch']
                require(x['layout']==site['layout'] and x['path']==site['path'] and
                        x['tp']==len(team) and x['member']==index,'LOCAL_GATE_OWNER')
            axis=x['replica_axis']
            steps=axis['steps']
            require(natural(axis['engine']) and axis['engine']==engine and natural(axis['no_forward'])
                    and natural(axis['dummy']) and x['first_failure'] is None and x['pins']>0 and
                    x['persistent_writes']==x['missing']==x['rejected']==0 and not x['idle']
                    and x['mode']==spec.mode and x['gain']==spec.gain
                    and x['reader']==spec.role.reader('q4') and x['role']==spec.role.key,'LOCAL_READER')
            samples=Samples(x,previous[rank] if previous else None,capacity)
            start=samples.start
            reads=padding=hits=changes_here=0
            states,positions,counts,collision={}, {}, Counter(),set()
            totals=Counter(valid=0,eligible=0,greedy=0,discarded=0,changed=0,mixed=0)
            gate=dict(expected=[0]*len(team),valid=0,changed=0,parts=0,empty=0)
            order=[]
            past=set()
            for i,step in enumerate(steps):
                slots,keys,lens=step['slots'],step['requests'],step['counts']
                require(0<len(keys)==len(set(keys))==len(lens)==len(set(slots))==len(slots)<=capacity
                        and all(digest(k) for k in keys) and all(natural(n) and n for n in lens)
                        and all(natural(s) and s<capacity for s in slots),'LOCAL_SLOT')
                meter=gate if i>=start else dict(expected=[0]*len(team),valid=0,changed=0,parts=0,empty=0)
                if name==GATE_NAME:
                    delta,read,pad=_shared(step,sites[str(rank)]['dispatch'],index,len(team),meter)
                    shape=step['receipt']['total']
                elif name==MLP_NAME:
                    delta,read,pad=_mlp(step,spec.gain,positions,i in samples.gaps)
                    shape=step['receipt']
                else:
                    require(name==SAMPLING_NAME,'LOCAL_VARIANT')
                    delta,read,pad=_counter(step,spec.gain,states,collision,
                                            totals if i>=start else Counter(),i in samples.gaps)
                    shape=step
                if name!=SAMPLING_NAME and 'physical' in step:
                    n=sum(lens)
                    actual=step['receipt']['total' if name==GATE_NAME else 'physical']
                    require(step['physical']==actual and actual in (n,((n+len(team)-1)//len(team))*len(team)),
                            'LOCAL_RUNNER_ROWS')
                order.append((keys,slots,lens,shape))
                if i<start:
                    past.update(keys)
                else:
                    reads+=read
                    padding+=pad
                    hits+=int(delta>0)
                    changes_here+=delta
                    require(past.isdisjoint(keys),'LOCAL_REQUEST_REUSED')
                    counts.update(dict(zip(keys,lens)))
            extra,unseen,tail=_local_tail(samples,name,spec,index,gate,totals,reads,padding,hits)
            unseen_hits.append(unseen)
            replica=(order,start,x['membership_sha256'],samples.signature,tail)
            require(copies is None or copies==replica,'LOCAL_TP_SCHEDULE')
            copies=replica
            changes.append(changes_here+extra)
        keys=set(counts)|past
        require(claimed.isdisjoint(keys),'LOCAL_DP_OWNERS')
        claimed.update(keys)
        repeated=collision.intersection(counts)
        changed=sum(changes)+sum(unseen_hits)>0
        if name==SAMPLING_NAME:
            counter=dict(observed_change=changed,request_detail_complete=not samples.hidden,
                         repeat_observed=bool(repeated))
            changed=changed and bool(repeated)
        groups.append(dict(engine=engine,members=list(team),unique=len(counts),scheduled=sorted(counts.values()),
            **samples.evidence(),omitted_hit_calls=unseen_hits,
            token_positions=[states[k]['positions'] for k in counts if k in states],
            batches=[len(s['counts']) for s in steps[start:]],changed_by_shard=changes,
            changed_and_read=changed,boundary_reads=0,repeated_sequences=len(repeated),
            sampled=[(counts[k],states[k]['first'],states[k]['tokens'],states[k]['seed'] is not None)
                     for k in counts if k in states],dummy=axis['dummy'],empty=axis['no_forward']))
        if name==SAMPLING_NAME:
            groups[-1]['counter_evidence']=counter
    return groups

def compare_deliveries(groups,rows):
    """Compare every delivered sequence, not its order within the HTTP wave."""
    from .visual_cases import text_request
    actual=Counter((n,cached,tuple(ids),random) for g in groups for n,cached,ids,random in g['sampled'])
    expected=Counter()
    for item in rows:
        response=item['response']
        tokens=response['choices'][0]['token_ids']
        cached=response['usage']['prompt_tokens_details']['cached_tokens']
        ran=text_request(item['index'],variant=SAMPLING_NAME)['temperature']>0
        expected[(len(response['prompt_token_ids'])-cached+len(tokens)-1,cached,tuple(tokens),ran)]+=1
    if not any(g.get('schedule_omitted') for g in groups):
        require(actual==expected,'CDF_DELIVERY')
        return
    # Each partial sequence must fit a distinct HTTP answer at its absolute positions.
    answers=list(expected.elements())
    candidates=[]
    for group in groups:
        for sample,pos in zip(group['sampled'],group['token_positions'],strict=True):
            n,first,ids,random=sample
            choices=[]
            for j,(total,cached,tokens,ran) in enumerate(answers):
                start=total+cached-len(tokens)
                if group['schedule_omitted']:
                    match=(n<=total and first>=cached and (not ids or random==ran) and
                           all(0<=p-start<len(tokens) and tokens[p-start]==v
                               for p,v in zip(pos,ids,strict=True)))
                else:
                    match=(n,first,tuple(ids),random)==answers[j]
                if match:
                    choices.append(j)
            candidates.append(choices)
    owner={}
    def assign(i,seen):
        for j in candidates[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or assign(owner[j],seen):
                    owner[j]=i
                    return True
        return False
    require(all(assign(i,set()) for i in range(len(candidates))),'CDF_DELIVERY')
