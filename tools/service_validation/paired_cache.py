"""Reconcile QSA/GDN publication, local ownership and consumption within a DP replica."""
from collections import Counter

from .dedicated_review import require
from .paired_text import natural,digest
from .paired_samples import Samples, growth, difference, schedule_budget


def _edges(spec,pool,step,history,seen,gap=False,older_gap=False):
    slots,keys,counts=step['slots'],step['requests'],step['counts']
    alias=spec.mode=='alias_lost_update'
    address=spec.mode=='misdirect_kv'
    tail=spec.mode=='tail_column'
    axis=[]
    taken=set()
    reads=changed=0
    current={}
    for item in step['decode']:
        k=item['request']
        require(k in keys and k not in current and (not alias or keys.index(k)==len(current)),
                'STATE_REQUEST')
        i=keys.index(k)
        pos,phys=item['position'],item['physical']
        require(set(item)==({'request','physical','slot','position','changed','read'}|
                ({'seed','destination'} if address and item['changed'] else set())) and
                type(item['slot']) is int and item['slot']==slots[i] and counts[i]==1 and
                natural(pos) and natural(phys) and phys not in taken and
                type(item['changed']) is type(item['read']) is bool,'STATE_SLOT')
        taken.add(phys)
        require(0<phys<pool['conv'][0] if alias else
                0<phys//128<pool['shape'][0] and phys%128==pos%128,'STATE_POOL')
        prev=history.get(k)
        if item['read']:
            if tail:
                require(item['changed'],'STATE_UNCHANGED_TAIL')
            else:
                require(pos>0 and (alias or phys%128>0) and (gap or prev and prev['changed'] and prev['slot']==slots[i] and prev['position']+1==pos
                        and (prev['physical']==phys if alias else
                             prev['physical']+1==phys)),'STATE_PREDECESSOR')
        if tail:
            require(item['read']==item['changed'],'STATE_TAIL_RESTORE')
        if address and item['changed']:
            older=seen.get(k)
            require(2<=phys%128<127 and pos>=2 and natural(item['destination']) and natural(item['seed'])
                    and item['destination']==phys-1 and item['seed']==phys-2 and
                    (gap or prev and not prev['changed'] and prev['slot']==slots[i] and
                     prev['position']+1==pos and prev['physical']==phys-1 and
                     (older_gap or older and not older['changed'] and older['slot']==slots[i]
                      and older['position']+2==pos and older['physical']==phys-2)),'STATE_ADDRESS')
        current[k]=item
        axis.append((i,pos,phys))
        reads+=item['read']
        changed+=item['changed']
    return current,axis,reads,changed


def _verify_totals(record,mode,writes,changes,reads,providers):
    require(record['readers']==writes,'STATE_RECORD_COUNT')
    if mode=='alias_lost_update':
        t=record['readback']
        require(t.get('reads',0)==reads and t.get('writes',0)==writes and
                t.get('changed',0)==changes,'STATE_ALIAS_READS')
        return
    t=record['cache']
    require(t.get('writers',0)==writes and t.get('changed',0)==changes and
            record['main_writes']==dict(providers) and sum(record['gbsa'].values())>=sum(providers.values())
            and set(record['gbsa'])<={'out','copy'},'STATE_WRITERS')
    if mode=='misdirect_kv':
        require(t.get('address_pairs',0)==changes and
                t.get('read_misdirected',0)==t.get('read_address_pairs',0)==reads,'STATE_PAIRS')
    elif mode=='tail_column':
        require(t.get('read_tail',0)==t.get('restored_tail',0)==reads==changes
                and t.get('changed_features',0)>=reads,'STATE_TAIL')
    else:
        require(mode=='key_post_int4' and t.get('read_quantized',0)==reads,'STATE_QUANT')


def _remaining(samples,mode,writes,changes,reads,providers,attempts,hits):
    """Check full read/write totals even when predecessor coordinates were not retained."""
    report,prior=samples.report,samples.prior
    alias=mode=='alias_lost_update'
    key='readback' if alias else 'cache'
    w='writes' if alias else 'writers'
    r={'alias_lost_update':'reads','misdirect_kv':'read_address_pairs',
       'tail_column':'read_tail','key_post_int4':'read_quantized'}[mode]
    current,old=report[key],prior.get(key,{})
    ingest=report.get('main_writes',{})
    _verify_totals(report,mode,current.get(w,0),current.get('changed',0),current.get(r,0),ingest)
    rest=difference(current,old,(w,'changed',r),{w:writes,'changed':changes,r:reads})
    unlogged,matched=samples.counters(attempts,hits)
    require(unlogged<=samples.hidden and
            unlogged<=rest[w]<=unlogged*samples.capacity and rest['changed']<=rest[w]
            and matched<=rest[r]<=min(rest[w],matched*samples.capacity)
            and samples.extra('readers',writes)==rest[w],'STATE_UNSAMPLED_READS')
    if not alias:
        missing=samples.partition('main_writes',providers,('independent','lightning_v2'))
        gbsa=samples.partition('gbsa',{},('out','copy'))
        require(sum(missing.values())==unlogged and sum(gbsa.values())>=attempts+unlogged,'STATE_WRITER')
        if mode=='tail_column':
            require(growth(current.get('changed_features',0),old.get('changed_features',0))>=reads+rest[r],
                    'STATE_TAIL')
    return reads+rest[r]


def _local(report,spec,engine,limit,prior,pool,sites=1):
    a=report['replica_axis']
    steps=a['steps']
    mode=spec.mode
    require(a['engine']==engine and natural(a['engine']) and natural(a['omitted'])
            and report['steps']==len(steps)+a['omitted'] and natural(a['dummy']) and natural(a['no_forward'])
            and report['pins']>0 and not report['idle'] and report['persistent_writes']==0
            and report['mode']==mode and report['reader']==spec.role.reader('q4')
            and report['role']==spec.role.key and report['gain']==spec.gain and
            report['first_failure'] is None and report['missing']==report['rejected']==0,'STATE_READER')
    samples=Samples(report,prior,limit,min(512,2048//sites))
    start=samples.start
    layout=[]
    active=set()
    requests=set()
    lengths=Counter()
    history={}
    older={}
    providers=Counter()
    hits=attempts=writes=changes=reads=0
    for idx,step in enumerate(steps):
        keys,slots,counts=step['requests'],step['slots'],step['counts']
        require(0<len(keys)==len(set(keys))==len(set(slots))==len(slots)==len(counts)<=limit
                and all(map(digest,keys)) and all(natural(x) and x<limit for x in slots)
                and all(natural(x) and x for x in counts),'STATE_FRAME')
        if idx>=start:
            require(active.isdisjoint(keys),'STATE_REUSED_REQUEST')
            lengths.update(dict(zip(keys,counts)))
        else:
            active.update(keys)
        requests.update(keys)
        current,axis,read,changed=_edges(spec,pool,step,history,older,idx in samples.gaps,idx-1 in samples.gaps)
        older,history=history,current
        if current:
            if mode!='alias_lost_update':
                require(step['writer'] in ('independent','lightning_v2'),'STATE_WRITER')
                if idx>=start:
                    providers[step['writer']]+=1
            if idx>=start:
                attempts+=1
                hits+=int(read>0)
        else:
            require('writer' not in step,'STATE_PREFILL_WRITE')
        if idx>=start:
            reads+=read
            writes+=len(current)
            changes+=changed
        layout.append((keys,slots,counts,axis,step.get('writer')))
    if prior is None and not samples.omitted:
        require(report['attempts']==dict(attempts=attempts,consumed=attempts,hits=hits,
                skips=attempts-hits,failed=0),'STATE_HITS')
        _verify_totals(report,mode,writes,changes,reads,providers)
    fresh=_remaining(samples,mode,writes,changes,reads,providers,attempts,hits)
    batches=[len(s['requests']) for s in steps[start:]]
    return (layout,start,report['membership_sha256'],samples.signature),requests,sorted(lengths.values()),batches,fresh


def _shared_blocks(step,plan,paths,pools,alias):
    slots=plan.get('shared_slots')
    if not slots:
        require('blocks' not in step,'STATE_UNBOUND_BLOCKS')
        return
    groups=step.get('blocks')
    require(isinstance(groups,dict) and set(groups)=={str(g) for g,_,_ in slots.values()},'STATE_SLAB_GROUPS')
    used=set()
    for blocks in groups.values():
        require(blocks and all(natural(x) and x>0 for x in blocks) and blocks==sorted(set(blocks))
                and used.isdisjoint(blocks),'STATE_SLAB_COLLISION')
        used.update(blocks)
    owners={}
    for path,point,pool in zip(paths,step['points'],pools,strict=True):
        name=path if alias else path+'.attn'
        if name not in slots:
            continue
        group,_,ratio=slots[name]
        blocks=groups[str(group)]
        limit=pool['conv'][0] if alias else pool['shape'][0]
        require(natural(ratio) and ratio>0 and (ratio==1 or not alias)
                and limit%ratio==0 and max(used)<limit//ratio,'STATE_SLAB_EXTENT')
        edges=point['decode']
        physical=[e['physical'] for e in edges]
        require(all(natural(p) and (p if alias else p//128//ratio) in blocks for p in physical)
                and owners.setdefault(group,physical)==physical,'STATE_SLAB_READER')


def _layered(report,spec,engine,capacity,prior,site):
    """Reuse single-owner checks with separate page histories on the one recorded axis."""
    from fault_injection.b3.environment import fingerprint
    paths=site['dispatch']['paths']
    pools=site['replica']['by_site']
    require(len(paths)>1 and len(set(paths))==len(paths)==len(pools),'STATE_SCOPE')

    alias=spec.mode=='alias_lost_update'
    totals=('phases','readback') if alias else ('main_writes','gbsa','cache')
    pending='awaiting_read' if alias else 'tracked'

    def split(value):
        axis=value['replica_axis']
        records=value['points']
        require([r['site'] for r in records]==paths and value['first_failure'] is None and
                value['membership_sha256']==fingerprint([r['membership_sha256'] for r in records])
                and value['readers']==sum(r['readers'] for r in records)
                and value[pending]==sum(r[pending] for r in records),'STATE_SITE_ORDER')
        for key in ('attempts',*totals):
            total=Counter()
            for row in records:
                total.update(row[key])
            require(dict(total)==value[key],'STATE_TOTALS')
        steps=[[] for _ in records]
        for step in axis['steps']:
            require(set(step)-{'blocks'}=={'requests','counts','slots','points'}
                    and [x['site'] for x in step['points']]==paths,'STATE_STEP_SITES')
            _shared_blocks(step,site['dispatch'],paths,pools,alias)
            for dst,point in zip(steps,step['points'],strict=True):
                require(set(point) in ({'site','decode'},{'site','decode','writer'}),'STATE_STEP_POINT')
                dst.append(dict(point,requests=step['requests'],counts=step['counts'],slots=step['slots']))
        return [dict(value,**{k:v for k,v in r.items() if k in (
            *totals,'readers','attempts','membership_sha256','first_failure')},
            replica_axis=dict(axis,steps=s)) for r,s in zip(records,steps,strict=True)]

    if prior is not None:
        require(report['replica_axis']['steps'][:len(prior['replica_axis']['steps'])]==prior['replica_axis']['steps'],
                'STATE_HISTORY')
    current=split(report)
    old=split(prior) if prior is not None else [None]*len(current)
    results=[_local(one,spec,engine,capacity,ref,pool,len(paths)) for one,ref,pool in
             zip(current,old,pools,strict=True)]
    _,keys,lengths,batches,_=results[0]
    require(all(x[1:4]==(keys,lengths,batches) for x in results),'STATE_SITE_AXIS')
    group_pages=[s.get('blocks') for s in report['replica_axis']['steps']]
    return (tuple(x[0] for x in results),group_pages),keys,lengths,batches,[x[-1] for x in results]


def summarize(owners,identities,name,reports,previous,sites):
    from fault_injection.b3.service_catalogue import CONTRACTS
    owners.verify_identities(identities)
    spec=CONTRACTS[name]
    require(tuple(reports)==owners.members and (previous is None or tuple(previous)==owners.members),
            'STATE_MEMBERS')
    schedule_budget(identities,reports)
    capacity=identities[0]['runtime']['capacity']
    require(natural(capacity) and capacity>0,'STATE_CAPACITY')
    seen=set()
    groups=[]
    for engine,team in enumerate(owners.tp):
        reference=None
        counts=[]
        for rank in team:
            scope=sites[str(rank)]['replica']
            prior=None if previous is None else previous[rank]
            if 'by_site' in scope:
                layout,keys,lengths,batches,fresh=_layered(reports[rank],spec,engine,capacity,prior,sites[str(rank)])
            else:
                require('points' not in reports[rank] and len(sites[str(rank)].get('dispatch',{}).get('paths',[None]))==1,
                        'STATE_SCOPE')
                layout,keys,lengths,batches,fresh=_local(reports[rank],spec,engine,capacity,prior,scope)
                plan=sites[str(rank)].get('dispatch',{})
                if plan.get('shared_slots'):
                    history=reports[rank]['replica_axis']['steps']
                    for step in history:
                        _shared_blocks(dict(step,points=[step]),plan,plan['paths'],[scope],
                                       spec.mode=='alias_lost_update')
                    layout=(layout,[s['blocks'] for s in history])
            if reference is not None:
                require(layout==reference,'STATE_TP_REPLICA')
            else:
                reference=layout
            counts.append(fresh)
        require(seen.isdisjoint(keys),'STATE_DP_REQUEST')
        seen.update(keys)
        layers=len(scope.get('by_site',[None]))
        evidence=Samples(reports[rank],prior,capacity,min(512,2048//layers)).evidence()
        if isinstance(counts[0],list):
            evidence.update(sites=sites[str(team[0])]['dispatch']['paths'],reads_by_shard_and_site=counts)
            consumed=all(all(c) for c in counts)
            counts=[sum(c) for c in counts]
        else:
            consumed=all(counts)
        groups.append(dict(engine=engine,members=list(team),scheduled=lengths,unique=len(lengths),
                           batches=batches,boundary_reads=0,changed_by_shard=counts,
                           changed_and_read=consumed,**evidence))
    return groups

def _warm_inputs():
    from .paired_text import payload
    import json
    return [json.dumps(payload(i,True,8),sort_keys=True).encode() for i in range(7)]


def _registered():
    from dcatpfi_tools import service_dedicated_worker as worker
    from fault_injection.b3 import service_cache_replica as cache
    if worker.selected_service() is None:
        return cache.NAMES
    return cache.DECLARED


def refreshed(doc,apis):
    """Join a field startup and the unarmed decode without altering either receipt."""
    from .paired_routes import check_responses
    from .paired_q4 import audit
    from fault_injection.b3.service_cache_replica import after_decode
    cold,=apis
    data=_warm_inputs()
    seen=set()
    audit(doc('cache-before'),apis)
    for label,indices in (('cache-warmup',[6]),('cache-decode',list(range(7)))):
        check_responses(doc(label),indices,data,seen,length=8)
        audit(doc(label+'-idle'),apis)
    require(doc('cache-discovery-command')==dict(argv=['dcat','list'],exit=0),'CACHE_DISCOVERY_CLI')
    return [after_decode(cold,doc('cache-discovery'),names=_registered())]


def before_permit(io,*,run,installed,expected):
    """Use only the four-member dedicated transport. No permit creation or retry."""
    from .paired_q4 import startup,audit
    from .visual_cases import ENDPOINT
    from fault_injection.b3.service_cache_replica import unavailable
    views=io.doc('startup')
    startup(views,run=run,installed=installed,expected=expected)
    require(not any(io.started(tag) for tag in ('cache-before','cache-warmup','cache-decode',
                'cache-discovery','permit-scope','catalogue')),'CACHE_ALREADY_STARTED')
    io.idle('cache-before')
    audit(io.doc('cache-before'),views)
    data=_warm_inputs()
    from .paired_routes import check_responses
    seen=set()
    for label,indices in (('cache-warmup',[6]),('cache-decode',list(range(7)))):
        io.infer(label,ENDPOINT,tuple((i,data[i]) for i in indices))
        check_responses(io.doc(label),indices,data,seen,length=8)
        io.idle(label+'-idle')
        audit(io.doc(label+'-idle'),views)
    io.command('cache-discovery',['dcat','list'])
    new=refreshed(io.doc,views)
    return new,unavailable(new[0],names=_registered())
