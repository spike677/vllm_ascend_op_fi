"""Reconcile local QSA work in a dedicated single-frontend DP2 service."""
from collections import Counter
import re

from .dedicated_review import require


def natural(n):
    return type(n) is int and n >= 0


def check_axis(report, engine, paths, shared, prior, *, capacity=8, prefix=False):
    """Reconstruct local effective rows from V2 spans, never from client batch size."""
    axis = report['replica_axis']
    steps = axis['steps']
    hidden=axis['omitted']
    require(natural(capacity) and capacity>0 and axis['engine'] == engine and natural(axis['engine']) and
            natural(hidden) and (not hidden or prefix and len(steps)==96)
            and hidden>=prior.get('omitted',0) and len(steps)<=96
            and len(steps)+hidden == report['steps'] == report['events'].get('steps', 0)
            and steps[:len(prior.get('steps', []))] == prior.get('steps', [])
            and all(natural(axis[k]) and axis[k] >= prior.get(k, 0)
                    for k in ('dummy', 'no_forward')), 'DP_QUERY_SEQUENCE')
    requests, fields, members, hits = {}, {}, Counter(), 0
    valid = multi = 0
    for step in steps:
        require('requests' in step, 'DP_QUERY_ATTRIBUTION_REQUIRED')
        counts, keys, slots = step['counts'], step['requests'], step['slots']
        n = len(counts)
        require(0 < n <= capacity and all(natural(v) and v for v in counts)
                and n == len(keys) == len(set(keys)) == len(slots) == len(set(slots))
                and all(re.fullmatch('[a-f0-9]{64}', k) for k in keys)
                and all(natural(v) and v < capacity for v in slots), 'DP_QUERY_ROWS')
        for key, slot in zip(keys, slots, strict=True):
            require(requests.setdefault(key, slot) == slot, 'DP_QUERY_STATE_SLOT')
        valid += sum(counts)
        members[str(n)] += 1
        multi += n > 1
        if shared and n > 1:
            evidence = step.get('shared_fields', {})
            require(set(evidence) == paths, 'DP_QUERY_SHARED_SET')
            for path, change in evidence.items():
                codes, scales, pair = change
                union = codes + scales - pair
                require(all(natural(v) for v in change) and pair <= min(codes, scales)
                        and union <= sum(counts), 'DP_QUERY_SHARED_FIELDS')
                hits += union > 0
                totals = fields.setdefault(path, [0, 0, 0])
                for i, value in enumerate(change):
                    totals[i] += value
        else:
            require('shared_fields' not in step, 'DP_QUERY_FALSE_BATCH')
    require(not report['open_step'] and not report['recovery_required'], 'DP_QUERY_INCOMPLETE')
    if not steps:
        require(not report['readers'] and not any(report['attempts'].values())
                and not any(report['events'].values()) and all(not report[k] for k in
                ('producer_members', 'physical_reads', 'valid_rows', 'physical_rows', 'changed_rows',
                 'multi_reads', 'multi_changed_rows', 'routes', 'route_sizes'))
                and not any(report['reader_routes'].values()), 'DP_QUERY_IDLE_WRITE')
    else:
        reported = report['producer_members']
        if hidden:
            # Counters cover all calls. Never invent source requests for the unseen suffix.
            for path in paths:
                tail=report['multi_reads'].get(path,0)-multi
                require(0<=tail<=hidden and report['physical_reads'][path]==report['steps']
                        and report['valid_rows'][path]>=valid+hidden+tail,'DP_QUERY_READS')
                if shared:
                    codes,scales,joint=fields.get(path,(0,0,0))
                    delta=report['changed_rows'][path]-codes-scales+joint
                    require(0<=delta<=report['valid_rows'][path]-valid and
                            (not delta or tail),'DP_QUERY_CHANGE')
            require(set(members)<=set(reported)
                    and all(n*len(paths)<=2*reported[k] for k,n in members.items())
                    and (not shared or hits<=report['attempts']['hits']<=hits+hidden*len(paths)),
                    'DP_QUERY_PREFIX')
            return set(requests),dict(engine=engine,valid=valid,steps=len(steps),omitted=hidden)
        require(set(reported) == set(members) and all(
                n * len(paths) <= 2 * reported[k] <= 2 * n * len(paths)
                for k, n in members.items()), 'DP_QUERY_BATCH')
        require(all(report['physical_reads'][p] == len(steps) and report['valid_rows'][p] == valid
                    and report['multi_reads'].get(p, 0) == multi for p in paths), 'DP_QUERY_READS')
        if shared:
            require(hits == report['attempts']['hits'] and all(
                    v[0] + v[1] - v[2] == report['changed_rows'][p]
                    for p, v in fields.items()), 'DP_QUERY_CHANGE')
    return set(requests), dict(engine=engine, requests=len(requests), valid=valid,
        steps=len(steps), multi=multi, dummy=axis['dummy'], no_forward=axis['no_forward'],
        batch_counts=dict(members), changed_fields=fields)


def check_routing(domains, expected):
    left, right = domains
    require(not left.intersection(right) and len(left) + len(right) == expected, 'DP_QUERY_TRAFFIC')


def engine_rows(owners, rank_keys, axes):
    """Reconcile TP copies of the same scheduled rows before counting DP traffic."""
    width=len(owners.tp[0])
    require(width and len(rank_keys)==len(axes)==len(owners.members)==2*width, 'DP_QUERY_DOMAINS')
    first=[]
    for engine in (0,1):
        begin=engine*width
        for i in range(begin,begin+width):
            require(axes[i]['engine']==engine and rank_keys[i]==rank_keys[begin]
                    and axes[i]['steps']==axes[begin]['steps'], 'DP_TP_REQUEST_ROWS')
        first.append(rank_keys[begin])
    require(first[0].isdisjoint(first[1]),'DP_QUERY_TRAFFIC')
    return first


def replica_readers(cycle, workers, dispatch, response, *, owners=None):
    """One business schedule per engine, one receipt per physical reader."""
    ranks=[w['rank'] for w in workers]
    require(len(workers)==len(response['ranks'])==len(cycle['distribution']) and
            all(map(natural,ranks)) and len(set(ranks))==len(ranks),'REPLICA_ROSTER')
    if owners is None:
        # Legacy two-card archives have one reader per engine. Do not infer a
        # TP group from the number of replies or from consecutive ranks.
        require([w['replica']['engine'] for w in workers]==[0,1],'REPLICA_OWNERS_REQUIRED')
    else:
        from .dedicated_review import check_members
        owners.verify_identities(workers)
        require(response['identity']==workers and response['service']==owners.service,
                'REPLICA_READER_IDENTITY')
        check_members(response['ranks'],owners.members,owners.boots)
    capacity=workers[0]['capacity']
    require(natural(capacity) and capacity>0 and all(
        natural(w['capacity']) and w['capacity']==capacity and
        (owners is None or (natural(w['runtime']['capacity']) and
                            w['runtime']['capacity']==capacity)) for w in workers),
        'REPLICA_CAPACITY')
    paths={p[k]:(p['layer'],k) for p in dispatch['readers'] for k in ('qkv','index')}
    require(len(paths)==cycle['binding_coverage']==2*len(dispatch['geometry']['layers']),
            'REPLICA_PATHS')
    resident=cycle.get('change_domain')=='persistent_operand'
    domains,axes=[],[]
    rows=[]
    for w,reply,checked in zip(workers,response['ranks'],cycle['distribution'],strict=True):
        engine=w['replica']['engine']
        report=reply['value']['report']
        keys,axis=check_axis(report,engine,set(paths),cycle['producer_mode']=='shared_int8',{},
                             capacity=capacity)
        require(natural(reply['rank']) and reply['rank']==w['rank']
                and checked['replica_axis']==axis, 'REPLICA_DOMAIN')
        domains.append(keys)
        axes.append(report['replica_axis'])
        reads=report['physical_reads']
        if resident:
            require(checked.get('reads_by_modified_path',{})==reads, 'PERSISTENT_READER')
        require(checked.get('path_changes',{})==report['changed_rows']
                and set(reads).issubset(paths), 'REPLICA_CHANGES')
        details=[]
        for path,(layer,role) in sorted(paths.items()):
            changed=report['changed_rows'].get(path,0)
            calls=reads.get(path,0)
            require(calls==axis['steps'] and (not resident or changed==0), 'REPLICA_STEPS')
            details.append(dict(path=path,layer=layer,role=role,calls=calls,
                                valid=report['valid_rows'].get(path,0),changed_input_rows=changed,
                                reads_of_modified_storage=calls if resident else 0))
        rows.append(dict(rank=w['rank'],engine=engine,steps=axis['steps'],
                         dummy=axis['dummy'],no_forward=axis['no_forward'],
                         valid=axis['valid'],batch_counts=axis['batch_counts'],physical=details))
    if owners is None:
        require(domains[0].isdisjoint(domains[1]),'REPLICA_DOMAIN')
    else:
        distinct=engine_rows(owners,domains,axes)
        require(cycle['waves'][-1]['engines']==[len(x) for x in distinct],'REPLICA_QUERY_COUNT')
    return rows


def last_read(previous, prepared, final, *, engines=(0,1)):
    """A query is sampled before the drain. Dummy V2 calls can finish later."""
    require(len(previous) == len(prepared) == len(final) == len(engines) and set(engines)=={0,1},
            'DP_QUERY_LAST_MEMBERS')
    extra = []
    for engine, phases in zip(engines,zip(previous, prepared, final, strict=True),strict=True):
        counts = []
        stable = []
        for record in phases:
            axis = record['replica_axis']
            require(axis['engine'] == engine and axis['omitted'] == 0 and natural(axis['dummy']),
                    'DP_QUERY_LAST_RANK')
            counts.append(axis['dummy'])
            stable.append(dict(record, replica_axis=dict(axis, dummy=0)))
        require(counts == sorted(counts) and stable[0] == stable[1] == stable[2],
                'DP_QUERY_LAST_READ')
        extra.append(dict(query=counts[0], prepared=counts[1], final=counts[2]))
    return extra


def persistent_cycle(apis, permit, opened, queries, closed, *, weight_layers=None):
    """Review one service generation, separate from output and qualification.

    A business row occurs once per source engine, although every TP member
    reads it. Reconcile all physical readers before deduplicating requests.
    """
    from dcatpfi_tools.service_replicas import merge_views
    from fault_injection.b3 import service_qsa_replicas as qsa
    from fault_injection.b3.service_snapshot_ownership import Owners
    from .dedicated_review import switch
    from .qsa_producer_review import classify_reads, production, verify_snapshots

    census=merge_views(apis)
    identities=apis[0]['identity']
    owners=Owners.bind(census,identities)
    members=owners.members
    width=len(owners.tp[0])
    engines=[i//width for i in range(len(members))]
    key=opened['active_key']['key']
    name=key[-1]
    require(census['profile']=='q4' and name in qsa.local.PERSISTENT and queries
            and closed['active_key'] is None, 'DP_SNAPSHOT_SCOPE')
    start,=switch(opened,key,apis,'enable',permit)
    stop,=switch(closed,key,apis,'disable',None)
    on,off=opened['evidence'],closed['evidence']
    require(on['operation']!=off['operation'] and on['site']==off['site']
            and set(on['discovery'])==set(map(str,members)), 'DP_SNAPSHOT_OPERATION')
    require(opened['active_key']==dict(name=name,owner=key[1],key=key,site=on['site'])
            and all(row.get('measurement_only',False) is False for row in on['applied']),
            'DP_SNAPSHOT_MODE')
    sites=[on['discovery'][str(r)] for r in members]
    binding=qsa.verify_sites(sites,owners,identities,name,weight_layers=weight_layers)
    require(all(s['witness']==permit['targets'][name][str(r)] and s['permit']==permit['sha256']
                and s['site']==on['site'] for s,r in zip(sites,members,strict=True)),
            'DP_SNAPSHOT_GRANTS')
    dispatch=sites[0]['dispatch']
    paths={v[k] for v in dispatch['readers'] for k in ('qkv','index')}
    contract=dict(mode=qsa.local.CONTRACTS[name].mode,recovery=dispatch['recovery'])
    result=dict(name=name,members=list(members),tp=[list(g) for g in owners.tp],
                binding=binding,qualification_granted=False)
    verify_snapshots(result,contract,sites,on,off,apis,paths,True,True)
    qsa.verify_copies(on['drained'],owners)
    for stage,label in [('drained','copied_before'),('applied','copied_after')]:
        result[label]=qsa.snapshot_copies(sites,on[stage],owners,stage)
        require(result[label]==on[label],'DP_SNAPSHOT_COPIES')
    if name in qsa.WEIGHTS:
        protected=result['copied_before']['protected']
        require(protected==result['copied_after']['protected']
                and paths.isdisjoint(protected['untouched']),'DP_SNAPSHOT_OUTSIDE')
    owners.clean(on['drained'],off['applied'])
    for before,site,after in zip(on['drained'],sites,off['verify'],strict=True):
        require(after['operands']==before['unmodified'] and after['scope']==site['ticket'],
                'DP_SNAPSHOT_RESTORED')

    prior=[{} for _ in members]
    branches=[{} for _ in members]
    observed=[]
    for reply in queries:
        require(reply['exit_code']==0 and reply['service']==owners.service and not reply['inflight']
                and reply['identity']==identities and reply['active_key']==opened['active_key']
                and reply['qualification_granted'] is False and
                [r['rank'] for r in reply['ranks']]==list(members),'DP_QUERY_GENERATION')
        domains=[]
        observed=[]
        reports=[]
        for i,item in enumerate(reply['ranks']):
            engine=engines[i]
            value=item['value']
            report=value['report']
            require(item['ok'] is True and value['owner']==key[1] and not report['idle']
                    and report['pins']>0 and report['first_failure'] is None and not report['rejected']
                    and 'numeric_sample' not in report and report['ticket']==sites[i]['ticket']
                    and report['snapshot']==on['applied'][i]['written'], 'DP_READER_TARGET')
            capacity=identities[i]['runtime']['capacity']
            require(capacity==identities[i]['capacity'], 'DP_QUERY_CAPACITY')
            keys,axis=check_axis(report,engine,paths,False,prior[i],capacity=capacity)
            current=report['replica_axis']
            domains.append(keys)
            groups={}
            if keys:
                production(report,paths,False,resident=True,capacity=capacity)
                groups=classify_reads(report,paths,False,branches[i])
                branches[i]=report['reader_routes']
            observed.append(dict(axis,rank=item['rank'],readers=report['readers'],branches=groups))
            reports.append(report)
            prior[i]=current
        first=engine_rows(owners,domains,prior)
    check_routing(first,stop-start)
    require(stop>start,'DP_NO_BUSINESS')
    result['dummy_tail']=last_read(reports,[r['report'] for r in off['prepared_workers']],
                                  [r['final'] for r in off['applied']],engines=engines)
    result.update(reads=observed,requests=stop-start,
                  unobserved=[r['rank'] for r in observed if not r['readers']])
    return result
