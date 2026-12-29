"""Independently reconstruct eligible physical reads on each DP destination."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_join import packets
from .dedicated_review import require
from .ep_scale_review import count_routes


def routes(records,group,layout,k,*,columns=None):
    """Enumerate by source, then check against physical destination addresses.

    This does not use the product dispatcher or the count sorter. Adjacent
    means the same request's last two rows routed to the same logical expert.
    """
    # The four writers consume two source batches. Each TP peer receives
    # the two local slot tables of its own DP column.
    local={r:rec['frame'] for r,rec in zip(group,records,strict=True)}
    if columns is None:
        frames=list(local.values())
    else:
        sources,_,_=columns.sources(records,group)
        frames=[r['frame'] for r in sources]
    extent=records[0]['extent']
    active={}
    for engine,frame in enumerate(frames):
        if frame['dummy']:
            require(frame['slots']==[],'EP_DUMMY_SLOTS')
            continue
        ids=frame['requests']
        require(len(set(frame['slots']))==len(ids)==len(frame['slots'])
                and all(len(v)==64 for v in ids),'EP_STATE_IDS')
        origin=engine*extent
        for count in frame['counts']:
            for i in range(count):
                active[origin+i]=(i>0 and i+1==count)
            origin+=count
        require(origin==engine*extent+frame['total'] and frame['total']<=extent,'EP_EXTENT')
    shared=[]
    observed={}
    for rank,r in zip(group,records,strict=True):
        actual=frames if columns is None else [local[p] for p in columns.column[rank]]
        require(r['frame_hash']==fingerprint(actual),'EP_FRAME_LINK')
        owned=layout.slots[layout.members.index(rank)]
        by_slot={}
        previous=[]
        addresses={}
        for row,last in active.items():
            for choice,expert in enumerate(r['ids'][row]):
                if expert not in owned:
                    continue
                slot=abs(r['expanded'][row*k+choice])
                require(slot not in by_slot and slot<sum(r['sizes']),'EP_SLOT_ALIAS')
                by_slot[slot]=(row,choice,expert)
                addresses[row,expert]=slot
        for row,last in active.items():
            if last:
                for slot,(_,_,expert) in sorted(by_slot.items()):
                    if addresses.get((row,expert))==slot and (row-1,expert) in addresses:
                        previous.append((slot,addresses[row-1,expert]))
        require(fingerprint(sorted(by_slot))==r['slots']
                and fingerprint([by_slot[i] for i in sorted(by_slot)])==r['owners']
                and fingerprint(previous)==r['previous'] and len(previous)==r['adjacent'],
                'EP_SLOT_LINK')
        if columns is not None:
            observed[rank]=dict(traffic=Counter(row//extent for row,_,_ in by_slot.values()),
                                seen={expert for _,_,expert in by_slot.values()})
        read=r['reads'][0] if 'reads' in r else {}
        if 'domains' in read:
            shared.append(read['domains'])
            for entry in read['domains']:
                engine=entry['engine']
                source=frames[engine]
                active_rows=sum(row//extent==engine for row,_,_ in by_slot.values())
                require(entry['local']==active_rows and entry['members']==len(source['requests'])
                        and not source['dummy'] and entry['tokens']==source['total'],'EP_SHARED_SOURCE')
                if len(source['requests'])==1:
                    require(entry['changed']==0 and entry['scale_bits'] is None,'EP_B1_WRITE')
    if shared:
        require(len(shared)==len(group),'EP_SHARED_MEMBER')
        for domains in zip(*shared,strict=True):
            i=domains[0]['engine']
            require(sum(d['local'] for d in domains)==frames[i]['total']*k and
                    all(d['engine']==i and d['scale_bits']==domains[0]['scale_bits'] for d in domains),
                    'EP_SHARED_COVERAGE')
    if columns is not None:
        return frames,observed


def canonical(value):
    return json.loads(json.dumps(value,allow_nan=False))


def consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout):
    group=owners.members
    opened=doc(label+'-open')
    epoch=fingerprint([opened['active_key']['key'],opened['evidence']['operation'],layout.identity])
    mode=contract['mode']
    require(owners.tp==tuple((r,) for r in group) and
            len(dispatch['paths'])==1 and 'allocation_budget' not in opened['evidence'],'EP_PACKET_GROUP')
    prior=[[],[]]
    changed=[Counter(),Counter()]
    effective=[0,0]
    for i,wave in enumerate(result['waves']):
        query=doc(label+'-query-'+str(i))
        rows=query['ranks']
        reports=[x['value']['report'] for x in rows]
        if 'ep_status_samples' in query:
            samples=query['ep_status_samples']
            require(1<=len(samples)<=3 and samples[-1]==[r['steps'] for r in reports]
                    and len(set(samples[-1]))==1 and
                    all(len(z)==len(group) and all(type(n) is int and n>=0 for n in z)
                        for z in samples) and
                    all(max(a)-min(a)==1 and all(x<=y for x,y in zip(a,b,strict=True))
                        for a,b in zip(samples,samples[1:])), 'EP_STATUS_SAMPLES')
            wave['samples']=samples
        recalculated=packets([dict(r,pending_join=True) for r in reports],layout,group,
                             k=dispatch['k'],epoch=epoch,mode=mode)
        require(canonical(recalculated)==reports,'EP_QUERY_JOIN')
        tokens,traffic,idle,seen=count_routes(reports,group,layout,dispatch['k'])
        start=len(prior[0])
        for pair in zip(*(e['records'][start:] for e in reports),strict=True):
            routes(pair,group,layout,dispatch['k'])
        stats=[]
        wave['readers']=wave.pop('images')
        for j,(rank,r) in enumerate(zip(group,reports,strict=True)):
            incoming=[traffic[source,rank] for source in range(len(group))]
            require(r['ticket']==sites[j]['ticket'] and r['records'][:start]==prior[j]
                    and len(r['records'])>start and idle[rank]==r['remote_to_idle']
                    and r['from_peer']==incoming[1-j] and sum(incoming)==r['active_pairs']
                    and r['experts_seen']==sorted(seen[rank]),'EP_QUERY_DRIFT')
            delta={key:v-changed[j][key] for key,v in r['changed'].items()}
            require(min(delta.values())>=0 and (sum(delta.values())>0)==(wave['hits'][j]>0)
                    and wave['hits'][j]==wave['calls'][j],'EP_QUERY_DELTA')
            wave.setdefault('valid_assignments',[]).append(sum(incoming)-effective[j])
            wave.setdefault('delta',[]).append(delta)
            changed[j]=Counter(r['changed'])
            effective[j]=sum(incoming)
            prior[j]=r['records']
            stats.append(dict(rank=rank,steps=r['steps'],dispatch_steps=r['dispatch_steps'],
                             active_pairs=r['active_pairs'],from_engine=incoming,remote_to_idle=idle[rank],
                             changed=r['changed'],adjacent=r['adjacent'],experts_seen=r['experts_seen'],
                             experts_unseen=sorted(set(layout.slots[layout.members.index(rank)])-seen[rank]),
                             nonbusiness_exceptions=r['nonbusiness_exceptions']))
    if mode=='shared_int8':
        groups=[]
        for step in zip(*prior,strict=True):
            for items in zip(*(r['reads'][0]['domains'] for r in step),strict=True):
                groups.append(dict(step=step[0]['step'],
                        **{k:items[0][k] for k in ('engine','members','tokens','scale_bits')},
                        changed=sum(r['changed'] for r in items),codes=sum(r['codes'] for r in items),
                        scales=sum(r['scales'] for r in items)))
        require(all(d['changed']==0 and d['scale_bits'] is None for d in groups if d['members']==1)
                and all(sum(w['hits'])==0 for w in result['waves'][:2]),'EP_NEGATIVE')
        result.update(cohorts=groups,b1_skips=sum(r['members']==1 for r in groups),
                      qualifying=sum(r['members']>=2 for r in groups),
                      effective=sum(r['members']>=2 and min(r['codes'],r['scales'])>0 for r in groups))
    roles=['w13','w2'] if mode in ('previous','transfer') else ['w13']
    across=sum(s['from_engine'][1-j] for j,s in enumerate(stats))
    require(across>0 and sum(tokens.values())*dispatch['k']==sum(effective),'EP_PAIR_TOTAL')
    result.update(readers=result.pop('images'),scope=dispatch['selection'],version=contract['version'],
                  operands=proofs,distribution=stats,placement=layout.identity,
                  persistent=sum(all(v>0 for v in w['hits']) for w in result['waves'])>=2,
                  change_on_all_paths=all(x[role]>0 for role in roles for x in changed) and
                          (mode!='shared_int8' or (result['effective']>0 and result['b1_skips']>0)),
                  all_experts_observed=all(not s['experts_unseen'] for s in stats),
                  cross_engine=across,remote_to_idle=sum(idle.values()),admitted_roles=roles,
                  source_tokens=[tokens[i] for i in range(len(group))],epoch=epoch,
                  mechanism=contract['relation'],unit=contract['unit'],target=dispatch['paths'][0],
                  opening=opened['elapsed_seconds'],cleanup=doc(label+'-clean')['elapsed_seconds'],
                  route_review=sha256(Path(__file__).read_bytes()).hexdigest())
    return result
