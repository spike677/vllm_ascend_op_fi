"""Validate ordered vocabulary shards per engine. No TP1 extrapolation."""
from collections import Counter
import hashlib

from fault_injection.b3.environment import fingerprint

from fault_injection.b3.service_catalogue import CONTRACTS,VOCAB_NAME,ORDER_NAME,NONFINITE_NAME,RANGE_NAME
from .dedicated_review import require
from .paired_text import digest,natural
from .paired_samples import Samples,growth,difference,schedule_budget


FIELDS={VOCAB_NAME:'vocabulary',ORDER_NAME:'reduction',NONFINITE_NAME:'nonfinite',RANGE_NAME:'cancellation'}
DELTAS={'baseline_deltas','order_deltas','output_deltas','tree_deltas'}
BOUNDARY={'nonfinite','positive_inf','negative_inf','nan','zeros','finite_nonzero'}


def _selection(s,capacity,name):
    keys,slots=s['requests'],s['slots']
    n=len(keys)
    done,lens,take=s['done'],s['lengths'],s['scheduled']
    require(0<n==len(set(keys))==len(slots)==len(set(slots))<=capacity
            and all(digest(k) for k in keys) and all(natural(k) and k<capacity for k in slots)
            and all(len(v)==n and all(natural(i) for i in v) for v in (done,lens,take,s['positions']))
            and all(0<=a<=b and c>0 for a,b,c in zip(done,lens,take)),'HEAD_SCHEDULE')
    valid=[i for i in range(n) if done[i]+take[i]>=lens[i]]
    selected=[] if name==RANGE_NAME and len(valid)<n else valid
    require(s['valid']==valid and s['selected']==selected,'HEAD_VALID_ROWS')
    return len(selected)


def assess(name,facts,n,columns,owner):
    """Keep order sensitivity, baseline segmentation and delivered effects independent."""
    if name==VOCAB_NAME or n==0:
        require(facts is None,'HEAD_UNEXPECTED_EDIT')
        return int(owner and n>0)
    size=n*columns
    require(isinstance(facts,dict) and all(natural(i) for i in facts.values()),'HEAD_READ_FACTS')
    if name==ORDER_NAME:
        require(facts.keys()==DELTAS and all(x<=size for x in facts.values()),'HEAD_REDUCTION')
        return int(facts['output_deltas']>0)
    if name==NONFINITE_NAME:
        require(facts==dict(changed=n),'HEAD_NONFINITE')
        return 1
    require(name==RANGE_NAME and facts.keys()==BOUNDARY and
            facts['nonfinite']==facts['nan']+facts['positive_inf']+facts['negative_inf'] and
            facts['nonfinite']+facts['zeros']+facts['finite_nonzero']==size,'HEAD_RANGE')
    return 1


def _ownership(name,site,rank,index,rep,nsteps,rows):
    block=rep[FIELDS[name]]
    p=site['ownership']['partition']
    spec=CONTRACTS[name]
    owner=name==VOCAB_NAME and rank==site['dispatch']['owner']
    require(block['partition']==p and block['member']==index and block['joined']==nsteps
            and rep['persistent_writes']==int(owner) and len(rep['persistent_sha256'])==int(owner),
            'HEAD_COLUMN')
    if name==VOCAB_NAME:
        patch=block['patch']
        require(block['rank']==rank and block['owner']==site['dispatch']['owner']
                and block['output_rows']==rows,'HEAD_VOCAB')
        if not owner:
            require(patch is None and not site['ownership']['local_rows'],'HEAD_NONOWNER_WRITE')
        else:
            require(patch['gain']==spec.gain and patch['source']==site['operands']['weight']['sha256']
                    and digest(patch['result']) and rep['persistent_sha256']==[patch['result']]
                    and patch['result']!=patch['source'] and patch['changed_codes']>0
                    and patch['changed_elements']>0 and patch['equal_rows']==[[0,1],[0,2],[1,2]],
                    'HEAD_COLLISION')
    elif name==ORDER_NAME:
        require(block['reverse_received_rows']==rows and block['groups']==spec.gain and
                block['partial_dtype']==block['accumulator_dtype']=='torch.bfloat16' and DELTAS<=block.keys(),'HEAD_REVERSE_READ')
    elif name==NONFINITE_NAME:
        require(block['received_rows']==block['changed']==rows and block['stage']=='projection_output'
                and block['global_column']==p['shard']['org_vocab_start_index'],'HEAD_SENTINEL_COLUMN')
    else:
        require(block['received_rows']==rows and not block['accumulator_proven'] and not block['output_replaced'],'HEAD_REAL_OPERANDS')


def _reconcile(samples,name,site,index,rank,selected,n,pad,hits,totals,owner):
    rep=samples.report
    block=rep[FIELDS[name]]
    old=samples.prior.get(FIELDS[name],{})
    skipped,extra=samples.counters(len(rep['replica_axis']['steps'])-samples.start,hits)
    rows=samples.extra('readers',n)
    other=samples.extra('padding',pad)
    lo,hi=samples.bounds
    require(skipped==samples.hidden and lo<=rows+other<=hi and extra<=rows,'HEAD_COUNTS')
    fields=DELTAS if name==ORDER_NAME else BOUNDARY if name==RANGE_NAME else ()
    changes=difference(block,old,fields,totals)
    if fields:
        cols=site['ownership']['partition']['weight_rows']
        if name==ORDER_NAME:
            require(all(v<=rows*cols for v in changes.values())
                    and extra<=changes['output_deltas']<=min(rows,extra*samples.capacity)*cols,
                    'HEAD_ORDER_TOTALS')
        else:
            require(changes['nonfinite']==sum(changes[k] for k in ('nan','positive_inf','negative_inf'))
                    and changes['nonfinite']+changes['zeros']+changes['finite_nonzero']==rows*cols
                    and growth(block['operand_reads'],old.get('operand_reads',0))==selected+extra
                    and block['partial_skips']==samples.total-block['operand_reads'],'HEAD_PARTIAL')
    if name==VOCAB_NAME and not owner:
        require(extra==0,'HEAD_NONOWNER_WRITE')
    elif name!=ORDER_NAME:
        require(extra<=rows<=extra*samples.capacity,'HEAD_DELIVERY_TOTAL')
    _ownership(name,site,rank,index,rep,samples.total,rep['readers'])
    if name==NONFINITE_NAME:
        changes={'changed':rows}
    return rows,extra,changes


def layout(name,rows,teams):
    """Expose the already verified layout, preserving TP order and excluding padding."""
    sites={s['rank']:s for s in rows}
    require(name in FIELDS and len(rows)==len(sites)==sum(map(len,teams))
            and set(sites)=={r for t in teams for r in t},'HEAD_LAYOUT_ROSTER')
    groups=[]
    for engine,team in enumerate(teams):
        parts=[]
        for index,rank in enumerate(team):
            site=sites[rank]
            part=site['ownership']['partition']
            shard=part['shard']
            weight=site['operands']['weight']
            dispatch=site['dispatch']
            lo,hi=shard['org_vocab_start_index'],shard['org_vocab_end_index']
            require(dispatch['group']==list(team) and part['local_rank']==index
                    and lo==(parts[-1]['columns'][1] if parts else 0)
                    and lo<hi<=lo+weight['shape'][0], 'HEAD_LAYOUT_SHARD')
            item=dict(rank=rank,boot=site['boot'],tp_index=index,columns=[lo,hi],
                      padding=weight['shape'][0]-(hi-lo),weight_shape=weight['shape'],
                      consumer=dispatch['consumer'])
            if name==VOCAB_NAME:
                item.update(owner=dispatch['owner']==rank,
                            undo_bytes=len(weight['local_rows'])*weight['shape'][1]*2)
            elif name==NONFINITE_NAME:
                item['inf_column']=lo
            elif name==RANGE_NAME:
                item['weight_backing_bytes']=dispatch['weight_backing']
            parts.append(item)
        require(parts[-1]['columns'][1]==part['org_vocab_size'],'HEAD_LAYOUT_WIDTH')
        groups.append(dict(engine=engine,members=list(team),shards=parts))
    return groups


def dual_evidence(name,cycles,teams):
    """Report missing evidence separately from successful replay and cleanup."""
    require([x['entry'] for x in cycles]==['dcat','dcatpfi-registry']
            and all(x['name']==name for x in cycles),'HEAD_ENTRY_IDENTITY')
    gaps={}
    for cycle in cycles:
        observed=cycle['vocabulary_groups']
        require([observed[i]['members'] for i in range(len(teams))]==[list(t) for t in teams]
                and len(observed)==len(teams),'HEAD_ENTRY_TEAMS')
        missing=[field for field in ('continued','both_groups_consumed','state_restored')
                 if cycle[field] is not True]
        if name==ORDER_NAME and cycle['order_demonstrated'] is not True:
            missing.append('same_call_order_and_output')
        if cycle.get('sampled_peer_delivery')!='matched':
            missing.append('sampled_peer_delivery')
        if missing:
            gaps[cycle['entry']]=missing
    return dict(required_entries_observed=not gaps,missing=gaps,
                full_replay=all(c['full_replay'] for c in cycles),
                kernel_overflow_proven=False,qualification_granted=False)


def _delivery(team,name,reports,previous,sites):
    """Compare one opt-in, post-variant send to each real sampler column."""
    packets=[]
    for rank in team:
        axis=reports[rank]['replica_axis']
        sample=axis.get('delivery_sample')
        if previous:
            old=previous[rank]['replica_axis'].get('delivery_sample')
            require(old is None or old==sample,'HEAD_PEER_DRIFT')
        packets.append(sample)
    if not any(s is not None for s in packets):
        require(not any(axis.get('delivery_requested') and any(t['selected'] for t in axis['steps'])
                        for axis in (reports[r]['replica_axis'] for r in team)),'HEAD_PEER_MISSING')
        return None
    require(all(type(s) is dict for s in packets),'HEAD_PEER_MISSING')
    for i,(rank,s) in enumerate(zip(team,packets,strict=True)):
        site=sites[str(rank)]
        part=site['ownership']['partition']
        shard=part['shard']
        cols=[shard['org_vocab_start_index'],shard['org_vocab_end_index']]
        steps=reports[rank]['replica_axis']['steps']
        first=next((k for k,t in enumerate(steps,1) if t['selected']),None)
        require(natural(s['step']) and first and s['step']==first==packets[0]['step']
                and s['rank']==rank and s['boot']==site['boot'] and s['op']==name
                and s['members']==list(team) and s['columns']==cols and cols[0]<cols[1]
                and s['rows']==steps[first-1]['selected'][:2] and digest(s['sent'])
                and s['axis']==fingerprint({k:steps[first-1][k] for k in
                                            ('requests','positions','slots','selected')})
                and digest(s['operation']) and s['operation']==packets[0]['operation']
                and len(s['received'])==len(team) and all(map(digest,s['received'])),
                'HEAD_PEER_AXIS')
        for j,source in enumerate(packets):
            require(s['received'][j]==source['sent'],f'HEAD_PEER_DELIVERY:{team[j]}->{rank}')
    return dict(step=packets[0]['step'],rows=packets[0]['rows'],
                columns=[s['columns'] for s in packets],members=list(team))


def summarize(owners,ids,name,reports,previous,sites):
    owners.verify_identities(ids)
    require(name in FIELDS and set(reports)==set(owners.members) and
            (previous is None or set(previous)==set(reports)) and
            len(owners.tp)==2 and all(len(t)==2 for t in owners.tp),'HEAD_ALL_WORKERS')
    return _shards(owners.tp,owners.members,ids,name,reports,previous,sites)


def _shards(teams,members,ids,name,reports,previous,sites):
    schedule_budget(ids,reports,'scheduled')
    flags=[reports[r]['replica_axis'].get('delivery_requested',False) for r in members]
    require(all(type(x) is bool and x==flags[0] for x in flags) and all(
            (flags[0] or 'delivery_sample' not in reports[r]['replica_axis']) and
            (not previous or previous[r]['replica_axis'].get('delivery_requested',False)==flags[0])
            for r in members),'HEAD_PEER_MODE')
    spec=CONTRACTS[name]
    groups=[]
    claimed=set()
    for engine,team in enumerate(teams):
        copies=None
        changes=[]
        readers=[]
        details=[]
        same_call=False
        for index,rank in enumerate(team):
            site=sites[str(rank)]
            x=reports[rank]
            axis=x['replica_axis']
            steps=axis['steps']
            require(site['dispatch']['group']==list(team) and site['rank']==rank
                    and x['mode']==spec.mode and x['gain']==spec.gain and x['role']==spec.role.key
                    and x['reader']==spec.role.reader('q4') and x['first_failure'] is None
                    and x['pins']>0 and not x['idle'] and x['rejected']==x['missing']==0
                    and natural(axis['engine']) and axis['engine']==engine and axis['outside']==0
                    and axis['sampled']==x['steps'],'HEAD_DELIVERY')
            samples=Samples(x,previous[rank] if previous else None,ids[0]['runtime']['capacity'])
            start=samples.start
            past=set()
            counts=Counter()
            delta=Counter()
            pad=changed=selected=read=0
            coordinates=[]
            owner=name==VOCAB_NAME and site['dispatch']['owner']==rank
            for i,s in enumerate(steps):
                k=_selection(s,ids[0]['runtime']['capacity'],name)
                coordinates.append({field:value for field,value in s.items() if field!='facts'})
                hit=assess(name,s['facts'],k,site['ownership']['partition']['weight_rows'],owner)
                if i<start:
                    past.update(s['requests'])
                else:
                    require(past.isdisjoint(s['requests']),'HEAD_REQUEST_REUSED')
                    counts.update(dict(zip(s['requests'],s['scheduled'])))
                    selected+=int(k>0)
                    pad+=len(s['requests'])-k
                    changed+=hit
                    read+=k
                    delta.update(s['facts'] or {})
                    if name==ORDER_NAME and hit and s['facts']['order_deltas']:
                        same_call=True
            rows,extra,remainder=_reconcile(samples,name,site,index,rank,selected,read,pad,changed,delta,owner)
            # Totals prove individual deltas. Only a retained call can join order and output.
            if samples.hidden:
                delta.update(remainder)
            current=(coordinates,start,x['membership_sha256'],samples.signature,x['readers'],x['padding'])
            require(copies is None or copies==current,'HEAD_TP_ORDER')
            copies=current
            changes.append(changed+extra)
            readers.append(read+rows)
            details.append(dict(delta))
        require(claimed.isdisjoint(past|set(counts)),'HEAD_DP_REQUEST')
        claimed.update(past|set(counts))
        delivery=_delivery(team,name,reports,previous,sites)
        groups.append(dict(engine=engine,members=list(team),unique=len(counts),scheduled=sorted(counts.values()),
            batches=[len(s['requests']) for s in steps[start:]],changed_by_shard=changes,
            reads_by_shard=readers,changed_and_read=any(changes) and all(readers),boundary_reads=0,
            **samples.evidence(),deltas=details,order_and_output_same_call=same_call,order_sensitive=(any(d.get('order_deltas',0)>0 for d in details)
                                           if name==ORDER_NAME else None)))
        if delivery is not None:
            groups[-1]['first_delivery_sample']=delivery
    return groups

def check_recovery(previous,evidence,sites,key,*,single=False):
    """Only the bound row-12 owner should have a small physical undo record."""
    result={}
    for prepared,applied in zip(evidence['prepared_workers'],evidence['applied'],strict=True):
        rank=applied['rank']
        site=sites[str(rank)]
        require(prepared['rank']==rank and rank in previous and rank not in result
                and prepared['binding']==key and applied['operands']==site['operands' if single else 'replica']
                and applied['idle_audit'] and applied['restored'] and applied['bytes_verified']
                and all(applied[k]==0 for k in ('leases','owners','bindings','hooks')),'HEAD_RESTORE_OWNER')
        report=previous[rank]
        require(report==prepared['report'],'HEAD_LAST_QUERY')
        packet=report['replica_axis'].get('delivery_sample')
        if packet:
            wanted=hashlib.sha256(repr((tuple(key),site['site'])).encode()).hexdigest()
            require(packet['operation']==wanted,'HEAD_PEER_GENERATION')
        final=dict(applied['final'])
        proof=[]
        if key[3]==VOCAB_NAME:
            proof=final.pop('physical_recovery')
            w=site['operands']['weight']
            wanted=([dict(before_sha256=w['sha256'],restored_sha256=w['sha256'],
                          bytes=2*w['shape'][1]*len(w['local_rows']))] if w['local_rows'] else [])
            require(proof==wanted,'HEAD_UNDO_BYTES')
        require(report==final,'HEAD_RESTORE_REPORT')
        result[str(rank)]=proof
    require(set(result)==set(map(str,previous))==set(sites),'HEAD_RESTORE_MEMBERS')
    return result


def verdict(name,waves,sites):
    """Never infer order sensitivity from a changed output or from another engine."""
    engines={}
    for wave in waves:
        for g in wave['groups']:
            e=engines.setdefault(g['engine'],dict(members=g['members'],valid_rows=0,
                delivered=0,order_sensitive=0,order_and_output=0))
            require(g['members']==e['members'],'HEAD_GROUP_DRIFT')
            e['valid_rows']+=g['reads_by_shard'][0]
            e['delivered']+=int(g['changed_and_read'])
            if name==ORDER_NAME:
                e['order_sensitive']+=int(g['order_sensitive'])
                e['order_and_output']+=int(g['order_and_output_same_call'])
    require(len(engines)==2 and {r for e in engines.values() for r in e['members']}==
            {int(r) for r in sites},'HEAD_ENGINE_SET')
    sampled={g['engine'] for wave in waves for g in wave['groups'] if g.get('first_delivery_sample')}
    return dict(vocabulary_groups=engines,
                sampled_peer_delivery=('matched' if sampled==set(engines) else
                                       'partial' if sampled else 'unobserved'),
                both_groups_consumed=all(e['valid_rows'] and e['delivered'] for e in engines.values()),
                order_demonstrated=(all(e['order_and_output'] for e in engines.values())
                                    if name==ORDER_NAME else None),
                kernel_overflow_proven=False)


def _single_positions(steps,active):
    """Check this short text protocol per request, once across equal TP axes."""
    sequences={}
    for step in steps:
        for i in step['selected']:
            key=step['requests'][i]
            seq=sequences.setdefault(key,[])
            pair=(step['lengths'][i],step['slots'][i])
            require((not seq or pair==seq[0]) and step['positions'][i]==pair[0]-1+len(seq),
                    'HEAD_SINGLE_POSITION')
            seq.append(pair)
    actual=Counter((seq[0][0],len(seq)) for seq in sequences.values())
    # Worker request keys are internal. Match the multiset within the wave,
    # without claiming that API response IDs equal the worker keys.
    expected=Counter((x['response']['usage']['prompt_tokens'],
                      x['response']['usage']['completion_tokens']) for x in active)
    require(actual==expected,'HEAD_SINGLE_SEQUENCE')
    return sum(size*count for (_,size),count in actual.items())


def single_delivery(doc,label,view,permit,opened,clean,inputs,response):
    """Reconcile one TP gather. This check grants no multi-engine credit."""
    import json
    from . import visual_cases
    from fault_injection.b3.service_head_replica import NAMES,validate_block,reduction
    key=opened['active_key']['key']
    name=key[3]
    ids=view['identity']
    team=tuple(view['members'])
    require(name in NAMES and view['frontend']['engines']==[0] and team==(0,1)
            and view['tp_groups']=={'0':list(team)} and len(ids)==2 and all(
            w['rank']==r and w['tp']==list(team) and w['runtime']['dp']==1 and
            w['profile']=='q4-tp2' and w['ep'] is None and 'replica' not in w
            for r,w in enumerate(ids)), 'HEAD_SINGLE_TEAM')
    sites=opened['evidence']['discovery']
    require(set(sites)==set(permit['targets'][name])=={'0','1'},'HEAD_SINGLE_SITES')
    for r,w in enumerate(ids):
        s=sites[str(r)]
        raw=view['sites'][r]['sites'][name]
        require(s['rank']==r and s['boot']==w['boot']==permit['boots'][str(r)]
                and raw['reason']=='ValueError SERVICE_READ_ONLY' and 'permit' not in raw
                and s['permit']==permit['sha256'] and s['witness']==permit['targets'][name][str(r)]
                and {k:v for k,v in raw.items() if k!='reason'}==
                    {k:v for k,v in s.items() if k!='permit'},'HEAD_SINGLE_GRANT')
    rows=[sites[str(r)] for r in team]
    (validate_block if name==VOCAB_NAME else reduction.validate_group)(rows,team,CONTRACTS[name])
    axis,=layout(name,rows,[team])
    previous=None
    waves=[]
    for i,indices in enumerate(inputs):
        def control(stage):
            return response(stage if not i else f'paired-{stage}-{i}',indices)
        base,active,after=control('base'),response('wave-'+str(i),indices),control('restored')
        diff=[]
        for index,a,b,c in zip(indices,base,active,after,strict=True):
            payload=visual_cases.text_request(index)
            del payload['logprobs'],payload['top_logprobs']
            digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            require(a['input_sha256']==b['input_sha256']==c['input_sha256']==digest
                    and all(x['response']['usage']['completion_tokens']==payload['max_tokens']
                            for x in (a,b,c)),'HEAD_SINGLE_INPUTS')
            diff.append(dict(index=index,changed=a['tokens']!=b['tokens'],
                             restored_equal=a['tokens']==c['tokens'],
                             text_changed=a['text']!=b['text'],text_restored_equal=a['text']==c['text']))
        reports={r['rank']:r['value']['report'] for r in doc(label+'-query-'+str(i))['ranks']}
        require(tuple(reports)==team,'HEAD_SINGLE_RANK')
        wave,=_shards([team],team,ids,name,reports,previous,sites)
        start=len(previous[team[0]]['replica_axis']['steps']) if previous else 0
        new_steps=reports[team[0]]['replica_axis']['steps'][start:]
        valid_rows=_single_positions(new_steps,active)
        require(wave['unique']==len(indices) and wave['changed_and_read'] and
                wave.get('first_delivery_sample',{}).get('members')==list(team) and
                wave['reads_by_shard']==[valid_rows]*len(team) and
                all(x['replica_axis']['delivery_requested'] and not x['replica_axis']['omitted']
                    for x in reports.values()),'HEAD_SINGLE_WAVE')
        wave['response_deltas']=diff
        wave['selection_rows']=valid_rows
        wave['same_call_by_shard']=[sum(bool(s['facts'] and s['facts']['order_deltas']
            and s['facts']['output_deltas']) for s in reports[r]['replica_axis']['steps'][start:])
            for r in team] if name==ORDER_NAME else None
        waves.append(wave)
        previous=reports
    undo=check_recovery(previous,clean['evidence'],sites,key,single=True)
    expected=[r for r,s in zip(team,axis['shards']) if name!=VOCAB_NAME or s['owner']]
    changed=[r for k,r in enumerate(team) if any(g['changed_by_shard'][k] for g in waves)]
    # A reduction may be exactly representable. Record such a shard separately
    # from an unexpected edit or missing consumer.
    require(set(changed)<=set(expected) and (name==ORDER_NAME or changed==expected),
            'HEAD_SINGLE_WRITERS')
    return dict(layout=axis,waves=waves,undo=undo,scope='single_tp2',dual_engine=False,
                expected_writers=expected,changed_members=changed,peer_sample_matched=True,
                effective_rows=sum(g['reads_by_shard'][0] for g in waves),
                order_demonstrated=(any(g['order_and_output_same_call'] for g in waves)
                                    if name==ORDER_NAME else None),
                kernel_overflow_proven=False,qualification_granted=False)
