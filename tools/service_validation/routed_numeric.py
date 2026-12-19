"""Reconstruct routed W13 observations from previously checked raw dispatch and return indices."""
from .projection_numeric import check, check_packet


def candidate(record, owned, engine, start, counts, link, step, mode, replay=False):
    """No runtime picker dependency. Invert selector assignments using the actual rank's slots."""
    if not counts or mode == 'shared_int8' and len(counts) < 2:
        return None
    check(0 <= start and start + sum(counts) <= len(record['ids']) and
          1 <= len(counts) <= 8 and all(type(n) is int and n > 0 for n in counts), 'ROUTE_EXTENT')
    picks, packed = [], []
    low = start
    k = len(record['ids'][0])
    for member, count in enumerate(counts):
        for row in range(low, low+count):
            slots = [(abs(record['expanded'][row*k+j]), expert)
                     for j,expert in enumerate(record['ids'][row]) if expert in owned]
            if slots:
                picks.append((member, row-start, *min(slots)))
                break
        if replay:
            routes = sum(expert in owned for ids in record['ids'][low:low+count] for expert in ids)
            if routes:
                packed.append(routes)
        low += count
    if not picks:
        return None
    members, offsets, slots, experts = zip(*picks)
    first,second = record['reads']
    check(first['role']=='w13' and first['fused'] and first['consumer_reads']==1
          and first['source_intact'] and second['role']=='w2' and
          second['reason']=='FUSED_SOURCE_UNEXPOSED' and not second['changed']
          and second['consumer_reads']==1, 'ROUTE_READER')
    if mode == 'shared_int8':
        domains = [v for v in first['domains'] if v['engine']==engine]
        check(len(domains)==1 and domains[0]['members']==len(counts)
              and domains[0]['tokens']==sum(counts) and domains[0]['local']>=len(picks)
              and domains[0]['scale_bits'] is not None, 'ROUTE_PEAK')
    return dict(**({'packed_rows': packed} if replay else {}), step=step, consumers=[link['path']], rows=[sum(counts)], members=len(counts),
                sampled=list(offsets), elements=len(picks)*link['width'],
                routed=dict(**link,engine=engine,start=start,members=list(members),
                            slots=list(slots),experts=list(experts)))


def identity(item):
    r = item['routed']
    return r['logical'], r['physical'], r['mapping'], r['engine']


def expected(reports, sites, mode, layered, replay=False):
    """One source for V1 replicas, independent sources for DP. No count-only matching."""
    from fault_injection.b3.service_expert_layers import decode_layers
    check(len(reports)==len(sites)==2, 'ROUTE_MEMBERS')
    check(not replay or layered and mode in ('requant','floor_fixed'), 'W13_ONLY')
    dispatch = sites[0]['dispatch']
    paths = dispatch['paths']
    out = [{},{}]
    if layered:
        raw = [decode_layers(r, s['rank'], paths) for r,s in zip(reports,sites,strict=True)]
        for path, layer, pair in zip(paths, dispatch['layers'], zip(*raw, strict=True), strict=True):
            link = dict(path=path, logical=layer, physical=layer, mapping='direct', width=dispatch['hidden'])
            for steps in zip(*pair, strict=True):
                for index,record in enumerate(steps):
                    for engine,peer in enumerate(steps):
                        key = layer,layer,'direct',engine
                        if key in out[index] or peer['frame']['dummy']:
                            continue
                        mapping = sites[index]['ownership']['mapping']
                        owned = {i for i,v in enumerate(mapping) if v>=0}
                        item = candidate(record, owned, engine, engine*record['extent'],
                                         peer['frame']['counts'], link, record['step'], mode, replay)
                        if item:
                            out[index][key] = item
    else:
        for index, (report,site) in enumerate(zip(reports,sites,strict=True)):
            plan = dispatch['replay']
            bounds = site['ownership']
            owned = range(bounds['start'],bounds['stop'])
            for r in report['routes']:
                physical, logical, mapping = r['physical'], r['layer'], r['mapping']
                key = logical,physical,mapping,0
                if key in out[index]:
                    continue
                step = report['batch_axis']['steps'][r['step']]
                use_tail = plan and step['compacted'] and logical>=plan['start']
                counts = step['retained'] if use_tail else step['scheduled']
                check(sum(counts)==r['rows'] and r['path']==paths[physical], 'ROUTE_WIDTH')
                link = dict(path=r['path'],logical=logical,physical=physical,mapping=mapping,
                            width=dispatch['hidden'])
                item = candidate(r, owned, 0, 0, counts, link, r['step']+1, mode)
                if item:
                    out[index][key] = item
    return out


def validated(scope, predicted, paths, mode, generation, replay=False):
    from dcatpfi_tools.service_projection_measurement import ROUTE_FIXED, schema
    check(scope['schema']==(ROUTE_FIXED if replay else schema(mode)) and scope['mode']==mode and scope['measurement_only'] is True and
          scope['generation']==generation and scope['qualification_granted'] is False and
          scope['error'] is None and scope['pending']==0, 'ROUTE_SCOPE')
    seen, covered = set(), set()
    for item in scope['samples']:
        key = identity(item)
        check('shared_gate' not in item and key not in seen and key in predicted and
              all((item.get('fixed_replay',{}).get(k) if k=='packed_rows' else item[k])==value
                  for k,value in predicted[key].items()), 'ROUTE_SLOT')
        seen.add(key)
        covered.update(item['consumers'])
        check_packet(item, mode, mode=='shared_int8')
        check(('fixed_replay' in item) is replay, 'W13_EXPECTED')
        if replay:
            from .projection_numeric import check_route_fixed
            check_route_fixed(item, mode)
        if mode=='shared_int8':
            check(item['rounding']['valid_rows']==item['rows'][0], 'ROUTE_SCALES')
    check(seen==set(predicted) and covered<=set(paths), 'ROUTE_MISSING')
    return dict(samples=scope['samples'],unobserved=sorted(set(paths)-covered))


def attach(doc, result, contract, layered, *, replay=False):
    """The normal dual-rank receipt validator runs before this extra diagnostic."""
    mode = contract['mode']
    check(result['program']=='dcat' and result['variant']==contract['name'] and
          result['states_restored'] and result['qualification_granted'] is False, 'ROUTE_TEST')
    label = 'dcat-'+result['public'].split('.')[-1]
    opened = doc(label+'-open')['evidence']
    sites = [opened['discovery'][str(i)] for i in (0,1)]
    paths = sites[0]['dispatch']['paths']
    check(all(r['measurement_only'] is True for r in opened['applied']) and
          [s['rank'] for s in sites]==[0,1] and
          (result['admitted_roles'] if layered else result['affected'])==['w13'], 'ROUTE_ARM')
    prior = [[],[]]
    for index in range(len(result['waves'])):
        rows = doc(label+'-query-'+str(index))['ranks']
        check([r['rank'] for r in rows]==[0,1], 'ROUTE_RANKS')
        reports = [r['value']['report'] for r in rows]
        for rank,report in enumerate(reports):
            sample = report['numeric_sample']
            check(sample['generation']==result['generation'] and sample['error'] is None and
                  sample['pending']==0 and sample['samples'][:len(prior[rank])]==prior[rank],
                  'ROUTE_REGRESSION')
            prior[rank] = sample['samples']
    predicted = expected(reports, sites, mode, layered, replay)
    result.update(producer_mode=mode, binding_coverage=len(paths), affected=['w13'], unavailable=['w2'],
                  numeric=[dict(rank=rank, **validated(r['numeric_sample'], predicted[rank],
                               paths, mode, result['generation'], replay)) for rank,r in enumerate(reports)])
