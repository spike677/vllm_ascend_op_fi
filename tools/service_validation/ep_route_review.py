"""Offline audit of the named AllGather route variants, tied to the installed code."""
from .dedicated_review import require
from .paired_q4 import require_ep_detail


def descriptions():
    from dcatpfi_tools.b3_public_names import service_public_names
    from fault_injection.b3.service_expert_binding import ROUTE_NAMES,routing_reader
    from fault_injection.b3.service_catalogue import describe,CONTRACTS
    names={item['internal_name']:key for key,item in service_public_names().items()
           if item['internal_name'] in ROUTE_NAMES}
    require(set(names)==set(ROUTE_NAMES),'EP_ROUTE_NAMES')
    capture=[dict(describe(n,'q4'),name=n,route=routing_reader(CONTRACTS[n])) for n in ROUTE_NAMES]
    return capture,[dict(c,public=names[c['name']],version=c['semantic_version']) for c in capture]


def _replay(reports,owners,layout,k,epoch,name,*,pending=False,paths=()):
    from dcatpfi_tools.service_ep_route import route_packets
    if paths:
        from functools import partial
        from dcatpfi_tools.service_ep_route import route_layers
        route_packets=partial(route_layers,paths=paths)
    else:
        require(all('paths' not in r and 'frames' not in r for r in reports),'EP_ROUTE_AXIS')
    from fault_injection.b3.service_catalogue import CONTRACTS
    require(len(reports)==len(owners.members) and all(
        r['pending_join'] is pending and not r['first_failure'] and not r['recovery_required']
        and not r['rejected'] and not r['attempts']['failed'] for r in reports),'EP_ROUTE_STATUS')
    actual=route_packets([dict(r,pending_join=True) for r in reports],layout,owners.members,
                         k=k,epoch=epoch,mode=CONTRACTS[name].mode,owners=owners,name=name)
    if not pending:
        require(actual==reports,'EP_ROUTE_REPLAY')
    require_ep_detail(actual)
    return actual


def _extend(prior,current,*,draining):
    for a,b in zip(prior,current,strict=True):
        n=a['steps']
        require(a['ticket']==b['ticket'] and n<=b['steps']
                and b['records'][:n]==a['records'] and b['domain_changes'][:n]==a['domain_changes'],
                'EP_ROUTE_PREFIX')
        if draining:
            require((not any(b['valid_tokens'][n:]) if 'valid_tokens' in b else
                        all(r['valid_rows']==0 and r['valid_by_engine']==[0,0] and
                        r.get('reason')=='NO_ACTIVE_ROUTES' for r in b['records'][n:]))
                    and a['active_pairs']==b['active_pairs'] and a['readers']==b['readers']
                    and a['changed_steps']==b['changed_steps'],'EP_ROUTE_LATE_WORK')


def last_read(previous,prepared,final,*,owners,layout,k,epoch,name,paths=()):
    args=owners,layout,k,epoch,name
    prior=_replay(previous,*args,paths=paths)
    require([r['rank'] for r in prepared]==list(owners.members)
            and [r['boot'] for r in prepared]==list(owners.boots),'EP_ROUTE_PREPARED')
    # PairedControl.rpc('status') replaces each raw Worker report with the
    # joined record before storing prepared_workers. Verify the whole result,
    # including remote owners, just as for the query and final read.
    before=_replay([r['report'] for r in prepared],*args,paths=paths)
    end=_replay(final,*args,paths=paths)
    _extend(prior,before,draining=True)
    _extend(before,end,draining=True)
    return end[0]['steps']-prior[0]['steps']


def _traffic(reports,owners,placement,k):
    # Reconstruct destinations from source tokens and logical IDs, independently
    # of the rank-local counters. This adapter excludes EPLB and replicas.
    members=owners.members
    destinations={e:r for r,slots in zip(placement.members,placement.slots,strict=True) for e in slots}
    require(placement.physical_to_logical==tuple(range(len(destinations))) and
            len(destinations)==sum(map(len,placement.slots)),'EP_ROUTE_REMAP')
    totals={r:[0,0,0] for r in members}
    for step in zip(*(r['records'] for r in reports),strict=True):
        head=step[0]
        counts=head['valid_by_engine']
        width=head['extent']
        for engine,team in enumerate(owners.tp):
            for r in team:
                side=step[members.index(r)]
                require(side['rank']==r and side['extent']==width
                        and sum(x is not None for x in side['source'])==counts[engine],
                        'EP_ROUTE_POSITION_COUNT')
            for i in range(counts[engine]):
                selected=head['ids'][engine*width+i]
                require(len(set(selected))==len(selected)==k,'EP_ROUTE_FANOUT')
                for expert in selected:
                    rank=destinations[expert]
                    local=next(e for e,group in enumerate(owners.tp) if rank in group)
                    row=totals[rank]
                    row[0]+=1
                    row[1]+=local!=engine
                    row[2]+=counts[local]==0
    for r,rep in zip(members,reports,strict=True):
        require(totals[r]==[rep['active_pairs'],rep['from_peer'],rep['remote_to_idle']],
                'EP_ROUTE_DESTINATION')
    return totals

def layer_records(reports,paths):
    """One ordinal per decoder layer. Call only with the verified launch paths."""
    from fault_injection.b3.service_expert_layers import decode_layers
    layers={rank:decode_layers(report,rank,paths) for rank,report in reports.items()}
    for i,path in enumerate(paths):
        yield path,{rank:dict(report['by_path'][path],records=layers[rank][i])
                    for rank,report in reports.items()}


def consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout):
    from fault_injection.b3.environment import fingerprint
    opened=doc(label+'-open')
    name=contract['name']
    k=dispatch['k']
    epoch=fingerprint([opened['active_key']['key'],opened['evidence']['operation'],layout.identity])
    require(all(r['dispatch']==dispatch for r in sites) and
            dispatch['routing_reader']==contract['route'] and
            dispatch['recovery']=='temporary_route','EP_ROUTE_SEMANTIC')
    paths=dispatch['paths'] if dispatch.get('layer_axis')=='ep_routes.1' else ()
    cumulative=[]
    result['readers']=result.pop('images')
    prior=None
    for i,wave in enumerate(result['waves']):
        wave['readers']=wave.pop('images')
        replies=doc(label+'-query-'+str(i))['ranks']
        reports=_replay([p['value']['report'] for p in replies],owners,layout,k,epoch,name,paths=paths)
        require(all(p['ticket']==proof['ticket'] for p,proof in zip(reports,proofs,strict=True)),
                'EP_ROUTE_SCOPE')
        if prior is not None:
            _extend(prior,reports,draining=False)
        start=prior[0]['steps'] if prior else 0
        step_changes=reports[0]['domain_changes'][start:]
        records=reports[0]['records'][start:]
        observed=sum(reports[0]['valid_tokens'][start:]) if paths else sum(x['valid_rows'] for x in records)
        require(observed>0 and len(step_changes)==len(records)
                and sum(wave['readers'])>0 and bool(sum(step_changes))==bool(sum(wave['hits'])),
                'EP_ROUTE_WAVE')
        wave.update(domain_changes=sum(step_changes),valid_tokens=observed,valid_pairs=observed*k*(len(paths) or 1),
                    changed_steps=[start+i for i,v in enumerate(step_changes,1) if v],
                    before_steps=start,after_steps=reports[0]['steps'])
        cumulative.extend(step_changes)
        prior=reports
    require(prior and prior[0]['domain_changes']==cumulative and sum(c>0 for c in cumulative)>=2,
            'EP_ROUTE_CHANGE')
    if paths:
        counts={r:[0,0,0] for r in owners.members}
        result['by_path']={}
        for path,records in layer_records(dict(zip(owners.members,prior,strict=True)),paths):
            visits=[records[r] for r in owners.members]
            by_member=_traffic(visits,owners,layout,k)
            for rank in owners.members:
                counts[rank]=[a+b for a,b in zip(counts[rank],by_member[rank],strict=True)]
            changes=sum(visits[0]['domain_changes'])
            result['by_path'][path]=dict(domain_changes=changes,consumed=bool(changes) and
                any(v['attempts']['consumed'] for v in visits),remote_to_idle=sum(v[2] for v in by_member.values()))
        result['all_sites_changed_and_read']=all(p['consumed'] for p in result['by_path'].values())
        result['paths']=list(paths)
    else:
        counts=_traffic(prior,owners,layout,k)
    require(sum(x[0] for x in counts.values())==sum(w['valid_pairs'] for w in result['waves']),
            'EP_ROUTE_TOTAL')
    # An overflow may target one owning rank only. A changed selector score
    # is replicated across the participants. Distinguish the two conditions.
    result.update(persistent=sum(w['domain_changes']>0 for w in result['waves'])>=2,
                  changed_on_each_rank=all(r['changed_steps'] for r in prior),
                  all_members_observed=all(r['active_steps'] and r['readers']>0 for r in prior),
                  named_site_consumed=all(r['attempts']['hits']==r['attempts']['consumed']
                                          for r in prior) and any(r['changed_steps'] for r in prior),
                  remote_pairs=sum(x[1] for x in counts.values()),remote_to_idle=sum(x[2] for x in counts.values()),
                  owned_pairs=[counts[r][0] for r in owners.members],domain_changes=sum(cumulative),
                  unit=prior[0]['change_unit'],branch='AllGather',layer=None if paths else 0,semantic_version=contract['version'],
                  selection_change_proven=False,final_effect_proven=False,
                  domain_sha256=prior[0]['domain_sha256'],target_filter=dispatch['filter'])
    return result
