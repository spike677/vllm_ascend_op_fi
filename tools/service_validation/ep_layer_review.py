"""Offline replay of complete, layer-specific expert routes."""
from collections import Counter

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_layers import decode_layers, layer_packets
from .dedicated_review import require
from .ep_packet_review import routes, canonical
from .ep_scale_review import count_routes
from .paired_q4 import require_ep_detail


def replay(side, group, placement, k, *, paths, mode, epoch, columns=None, owners=None, name=None):
    join=layer_packets
    opts={}
    if columns is not None:
        from dcatpfi_tools.service_ep_stack_call import stack_packets
        join=stack_packets
        opts.update(owners=owners,columns=columns,name=name)
    checked=join([dict(r,pending_join=True) for r in side],placement,group,
                 k=k,epoch=epoch,mode=mode,paths=paths,**opts)
    require(canonical(checked)==side,'EP_STACK_JOIN')
    require_ep_detail(checked)
    return [decode_layers(r,member,paths) for member,r in zip(group,side,strict=True)]


def last_read(previous, final, group, placement, k, *, packet):
    """Each newly observed dispatch must consist exclusively of matched dummy frames."""
    paths=packet['paths']
    before=previous[0]['steps']
    delta=final[0]['steps']-before
    require(delta>=0,'EP_STACK_TRUNCATED')
    replay(previous,group,placement,k,**packet)
    layers=replay(final,group,placement,k,**packet)
    for a,b,records in zip(previous,final,layers,strict=True):
        require(a['records']==b['records'][:before] and
                all(item['frame']['dummy'] is True for calls in records for item in calls[before:]),
                'EP_STACK_LATE_WORK')
        for key in ('ticket','paths','epoch','readers','active_pairs','changed','per_engine','from_peer',
                    'remote_to_idle','adjacent','experts_seen','dispatch_steps','pins'):
            require(a[key]==b[key], 'EP_STACK_FINAL_DRIFT')
        inc=delta*len(paths)
        require(b['attempts']==dict(a['attempts'],attempts=a['attempts']['attempts']+inc,
                                    skips=a['attempts']['skips']+inc),'EP_STACK_ATTEMPTS')
    return delta


def column_counts(pair,group,layout,k,columns):
    """Independently count logical inputs once, then map each choice to a physical slot."""
    tokens,traffic,idle=Counter(),Counter(),Counter()
    seen={rank:set() for rank in group}
    require(layout.physical_to_logical==tuple(range(len(layout.physical_to_logical))),
            'EP_STACK_EXPERT_MAP')
    for step in zip(*pair,strict=True):
        frames,by_rank=routes(step,group,layout,k,columns=columns)
        for dp,f in enumerate(frames):
            if not f['dummy']:
                tokens[dp]+=f['total']
        for rank,observation in by_rank.items():
            seen[rank].update(observation['seen'])
            for dp,n in observation['traffic'].items():
                traffic[dp,rank]+=n
                if frames[columns.engine[rank]]['dummy']:
                    idle[rank]+=n
    require(sum(tokens.values())*k==sum(traffic.values()),'EP_STACK_CARDINALITY')
    return tokens,traffic,idle,seen


def joint_slots(domains):
    # service_expert_shared measures |codes|, |scales| and |codes OR scales|
    # over one physical gather operand. Intersect before summing across ranks.
    return sum(d['codes']+d['scales']-d['changed'] for d in domains if d['members']>=2)


def consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout,*,columns=None):
    group=owners.members
    opened=doc(label+'-open')
    epoch=fingerprint([opened['active_key']['key'],opened['evidence']['operation'],layout.identity])
    paths=dispatch['paths']
    k,mode=dispatch['k'],contract['mode']
    roles=['w13','w2'] if mode in ('previous','transfer') else ['w13']
    packet={}
    engine={r:i for i,r in enumerate(group)}
    if columns is not None:
        require(dispatch.get('column_return')=='dp_tp.1' and columns.members==group
                and len(paths)==len(dispatch['layers']) and len(owners.tp)==2,'EP_COLUMN_SCOPE')
        packet=dict(columns=columns,owners=owners,name=contract['name'])
        engine=columns.engine
    else:
        require(owners.tp==tuple((r,) for r in group) and len(group)==2,'EP_STACK_GROUP')
    require(len(paths)>1 and 'allocation_budget' not in opened['evidence'],'EP_STACK_GROUP')
    prior=[[] for _ in group]
    prior_reads=[Counter() for _ in group]
    for i,wave in enumerate(result['waves']):
        reply=doc(label+'-query-'+str(i))
        reports=[x['value']['report'] for x in reply['ranks']]
        samples=reply['ep_status_samples']
        require(1<=len(samples)<=3 and samples[-1]==[r['steps'] for r in reports]
                and len(set(samples[-1]))==1 and all(len(z)==len(group) and all(
                    type(n) is int and n>=0 for n in z) for z in samples)
                and all(max(a)-min(a)==1 and all(x<=y for x,y in zip(a,b,strict=True))
                        for a,b in zip(samples,samples[1:])), 'EP_STACK_STATUS')
        wave['samples']=samples
        layers=replay(reports,group,layout,k,paths=paths,mode=mode,epoch=epoch,**packet)
        wave['readers']=wave.pop('images')
        start=len(prior[0])
        for j,r in enumerate(reports):
            require(r['ticket']==sites[j]['ticket'] and r['records'][:start]==prior[j] and
                    len(r['records'])>start,'EP_STACK_PREFIX')
            delta={key:v-prior_reads[j][key] for key,v in r['changed'].items()}
            require(min(delta.values())>=0 and (sum(delta.values())>0)==(wave['hits'][j]>0)
                    and wave['hits'][j]==wave['calls'][j],'EP_STACK_DELTA')
            wave.setdefault('delta',[]).append(delta)
            prior_reads[j]=Counter(r['changed'])
            prior[j]=r['records']
        for pair in zip(*layers,strict=True):
            for step in zip(*(visits[start:] for visits in pair),strict=True):
                if columns is None:
                    routes(step, group, layout, k)
                elif mode=='shared_int8':
                    totals=wave.setdefault('joint_by_owner',[0]*len(group))
                    for j,r in enumerate(step):
                        totals[j]+=joint_slots(r['reads'][0]['domains'])
                    wave['joint_slots']=sum(totals)
    local_tokens=None
    missing=[[] for _ in group]
    layers_seen=[{} for _ in group]
    shared_counts={}
    for path,pair in zip(paths,zip(*layers,strict=True),strict=True):
        if columns is None:
            tokens,traffic,idle,seen=count_routes([{'records':r} for r in pair],group,layout,k)
        else:
            tokens,traffic,idle,seen=column_counts(pair,group,layout,k,columns)
        require(local_tokens is None or tokens==local_tokens,'EP_STACK_ORIGINS')
        local_tokens=tokens
        if mode=='shared_int8':
            # A shared scale belongs to one scheduler, never to two DP peers.
            counts=Counter()
            for step in zip(*pair,strict=True):
                for domains in zip(*(r['reads'][0]['domains'] for r in step),strict=True):
                    if domains[0]['members']==1:
                        counts['single']+=1
                    elif columns is not None:
                        joint=joint_slots(domains)
                        counts['joint_slots']+=joint
                        counts['effective']+=int(joint>0)
                    elif all(sum(d[key] for d in domains)>0 for key in ('codes','scales')):
                        counts['effective']+=1
            shared_counts[path]=dict(counts)
        for j, (rank,rep) in enumerate(zip(group,reports,strict=True)):
            x=rep['by_path'][path]
            vector=[traffic[i,rank]for i in range(len(owners.tp))]
            owned=set(layout.slots[layout.members.index(rank)])
            require(idle[rank]==x['remote_to_idle'] and x['from_peer']==vector[1-engine[rank]]
                    and sum(vector)==x['active_pairs'] and x['experts_seen']==sorted(seen[rank])
                    and seen[rank]<=owned,'EP_STACK_OWNERS')
            missing[j].extend([path+'.'+key for key in roles if not x['changed'][key]])
            layers_seen[j][path]=dict(incoming=vector,remote_to_idle=idle[rank],changed=x['changed'],
                adjacent=x['adjacent'],unseen=sorted(owned-seen[rank]),orders_sha256=x['orders_sha256'])
    stats=[]
    for j,(rank,rep) in enumerate(zip(group,reports,strict=True)):
        parts=layers_seen[j]
        incoming=list(map(sum,zip(*(x['incoming'] for x in parts.values()),strict=True)))
        require(sum(incoming)==rep['active_pairs'] and incoming[1-engine[rank]]==rep['from_peer'],'EP_STACK_TOTAL')
        stats.append(dict(rank=rank,steps=rep['steps'],dispatch_steps=rep['dispatch_steps'],
                          active_pairs=sum(incoming),from_engine=incoming,remote_to_idle=rep['remote_to_idle'],
                          missing_changes=missing[j],by_path=parts,changed=rep['changed'],
                          nonbusiness_exceptions=rep['nonbusiness_exceptions']))
    across=sum(r['from_peer'] for r in reports)
    require(across>0 and sum(local_tokens.values())*k*len(paths)==sum(r['active_pairs']for r in reports),
            'EP_STACK_TRAFFIC')
    common=True
    if mode=='shared_int8':
        require(all(sum(w['hits'])==0 for w in result['waves'][:2]),'EP_STACK_SINGLE')
        common=all(c.get('single') and c.get('effective') for c in shared_counts.values())
    result.update(readers=result.pop('images'),scope=dispatch['selection'],version=contract['version'],
                  operands=proofs,distribution=stats,placement=layout.identity,shared_batches=shared_counts,
                  persistent=sum(all(v>0 for v in w['hits']) for w in result['waves'])>=2,
                  change_on_all_paths=not any(missing) and common,
                  all_experts_observed=all(not x['unseen']for p in layers_seen for x in p.values()),
                  stack_cross_engine=across,remote_to_idle=sum(r['remote_to_idle']for r in reports),
                  admitted_roles=roles,source_tokens=[local_tokens[i]for i in range(len(owners.tp))],
                  epoch=epoch,mechanism=contract['relation'],unit=contract['unit'],paths=paths,
                  opening=opened['elapsed_seconds'],cleanup=doc(label+'-clean')['elapsed_seconds'])
    if columns is not None:
        result.update(branch='AllGather',column_returns=reports[0]['column_returns'],
                      tp=owners.tp,ep=owners.ep,layer_axis=dispatch['layer_axis'],
                      opaque_activation_layers=dispatch['opaque_activation_layers'])
        if mode=='shared_int8':
            joint=[i for i,w in enumerate(result['waves']) if w['joint_slots']>0]
            require(sum(w['joint_slots'] for w in result['waves'])==
                    sum(v.get('joint_slots',0) for v in shared_counts.values()),'EP_STACK_JOINT')
            result.update(first_joint_wave=joint[0] if joint else None,
                          persistent=len(joint)>=2,per_request_attribution=False)
        else:
            result['persistent']=sum(sum(w['hits'])>0 for w in result['waves'])>=2
    return result
