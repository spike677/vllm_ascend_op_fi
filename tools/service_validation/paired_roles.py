"""Join real business rows to shared-MLP slices, HC reads and categorical counters."""
from collections import Counter, defaultdict

from fault_injection.b3.service_catalogue import CONTRACTS,GATE_NAME,MLP_NAME,SAMPLING_NAME
from .dedicated_review import require
from .paired_text import digest,natural


def _counter(step,period,states,collisions,totals):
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
            states[key]=dict(slot=slot,seen={},tokens=[],first=position-count+1,seed=None)
        s=states[key]
        require(slot==s['slot'] and s['first']>=0 and ('last' not in s or
                s['last']+count==position),'CDF_SEQUENCE')
        s['last']=position
        if i in valid:
            s['tokens'].append(token)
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


def _mlp(step,period,positions):
    proof=step['receipt']
    valid=sum(step['counts'])
    selected=0
    for key,start,n in zip(step['requests'],proof['first'],step['counts'],strict=True):
        require(natural(start) and positions.get(key,start)==start,'LOCAL_MLP_POSITION')
        positions[key]=start+n
        selected+=len(range(start+(-start)%period,start+n,period))
    require(natural(proof['physical']) and proof['physical']>=valid and
            proof['reader'] in ('combine','combine_and_mix') and
            proof['valid']==valid and proof['selected']==selected and
            natural(proof['changed']) and proof['changed']<=selected,'LOCAL_MLP_MASK')
    return proof['changed'],len(step['counts']),proof['physical']-valid


def summarize(owners,identities,name,reports,previous,sites):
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
        for index,rank in enumerate(team):
            x=reports[rank]
            axis=x['replica_axis']
            steps=axis['steps']
            require(axis['engine']==engine and axis['omitted']==0 and natural(axis['no_forward'])
                    and natural(axis['dummy']) and x['first_failure'] is None and x['pins']>0 and
                    x['persistent_writes']==x['missing']==x['rejected']==0 and not x['idle']
                    and x['steps']==len(steps) and x['mode']==spec.mode and x['gain']==spec.gain
                    and x['reader']==spec.role.reader('q4') and x['role']==spec.role.key,'LOCAL_READER')
            start=0
            if previous:
                old=previous[rank]['replica_axis']
                start=len(old['steps'])
                require(steps[:start]==old['steps'] and axis['dummy']>=old['dummy'] and
                        axis['no_forward']>=old['no_forward'],'LOCAL_STEP_HISTORY')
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
                if name==GATE_NAME:
                    delta,read,pad=_shared(step,sites[str(rank)]['dispatch'],index,len(team),gate)
                    shape=step['receipt']['total']
                elif name==MLP_NAME:
                    delta,read,pad=_mlp(step,spec.gain,positions)
                    shape=step['receipt']
                else:
                    require(name==SAMPLING_NAME,'LOCAL_VARIANT')
                    delta,read,pad=_counter(step,spec.gain,states,collision,totals)
                    shape=step
                order.append((keys,slots,lens,shape))
                reads+=read
                padding+=pad
                hits+=int(delta>0)
                if i<start:
                    past.update(keys)
                else:
                    changes_here+=delta
                    require(past.isdisjoint(keys),'LOCAL_REQUEST_REUSED')
                    counts.update(dict(zip(keys,lens)))
            require(x['readers']==reads and x['padding']==padding and
                    x['attempts']==dict(attempts=len(steps),consumed=len(steps),failed=0,
                                        hits=hits,skips=len(steps)-hits),'LOCAL_COUNTERS')
            if name==GATE_NAME:
                require(gate==x['gate'],'LOCAL_GATE_TOTALS')
            if name==SAMPLING_NAME:
                require(x['sampling']==dict(totals,operation=spec.mode,version=spec.version),'CDF_TOTALS')
            replica=(order,start,x['membership_sha256'])
            require(copies is None or copies==replica,'LOCAL_TP_SCHEDULE')
            copies=replica
            changes.append(changes_here)
        keys=set(counts)|past
        require(claimed.isdisjoint(keys),'LOCAL_DP_OWNERS')
        claimed.update(keys)
        repeated=collision.intersection(counts)
        changed=sum(changes)>0
        if name==SAMPLING_NAME:
            changed=changed and bool(repeated)
        groups.append(dict(engine=engine,members=list(team),unique=len(counts),scheduled=sorted(counts.values()),
            batches=[len(s['counts']) for s in steps[start:]],changed_by_shard=changes,
            changed_and_read=changed,boundary_reads=0,repeated_sequences=len(repeated),
            sampled=[(counts[k],states[k]['first'],states[k]['tokens'],states[k]['seed'] is not None)
                     for k in counts if k in states],dummy=axis['dummy'],empty=axis['no_forward']))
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
    require(actual==expected,'CDF_DELIVERY')
