"""Cross-check replicated visual, projection and communication targets in a measured DP2 census.

Read-only matching never supplies an activation grant. The complete launch and
ordered memberships must still agree at activation and on the pinned binding.
"""
from dataclasses import dataclass

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_admission import location_identity
from fault_injection.b3.service_catalogue import CONTRACTS, PATCH_NAMES
from .service_replicas import inventory_receipt, verify_identity
from .service_transition_evidence import _check as require


@dataclass(frozen=True)
class VisualTarget:
    name: str
    site: str
    model: str
    launch: str
    workers: tuple
    ep: tuple
    software: str
    digest: str

    def validate(self, census):
        roster = tuple((r, census['boots'][r], i) for i in sorted(census['tp']) for r in census['tp'][i])
        require(self.name in PATCH_NAMES and self.model == census['profile']
                and self.launch == census['operation'] and self.ep == tuple(census['ep'])
                and self.workers == roster, 'STALE_VISUAL_TARGET')


def visual_target(census, identity, sites, name, *, software):
    """Resolve the actual groups independently before comparing replicas."""
    from fault_injection.b3.service_visual_site import validate_group, visual_dispatch
    require(name in PATCH_NAMES and type(software) is str and len(software) == 64, 'VISUAL_SCOPE')
    spec = CONTRACTS[name]
    model = census['profile']
    tp = census['tp']
    ranks = tuple(r for i in sorted(tp) for r in tp[i])
    require(type(identity) is dict and type(sites) is dict
            and all(type(k) is int for k in (*identity, *sites))
            and set(sites) == set(identity) == set(ranks), 'VISUAL_WORKERS')
    groups = {i: [dict(rank=r, identity=identity[r], boot=census['boots'][r]) for r in tp[i]]
              for i in sorted(tp)}
    require(verify_identity(census, groups, software) == tp, 'VISUAL_TP')
    require(census['ep'] == identity[ranks[0]]['ep'], 'VISUAL_EP')
    site = ('visual' if model == 'q4' else 'vision') + '.patch_embed.proj'
    method = 'Q4Visual' if model == 'q4' else 'V41Visual'
    launch = census['operation']
    first = sites[ranks[0]]
    common = dict(visual_dispatch(first['dispatch']), group=[])
    workers, witnesses = [], []
    for engine in sorted(tp):
        validate_group([sites[r] for r in tp[engine]], tp[engine], spec)
        for r in tp[engine]:
            record, x = sites[r], identity[r]
            runtime = x['runtime']
            require(runtime['prefix'] is x['prefix'] is census['prefix']
                    and runtime['asynchronous'] is x['async_scheduling'] is census['async_scheduling']
                    and runtime['eager'] is True and runtime['runner'] == ('v2' if model=='q4' else 'v1')
                    and all(runtime[k] is False for k in ('dbo','external_kv','speculative','lora'))
                    and all(type(runtime[k]) is int and runtime[k] == 1 for k in ('pcp','dcp','pp')),
                    'VISUAL_RUNTIME')
            route = record['dispatch']
            require(record['site'] == site and record['method'] == method
                    and record['role'] == spec.role.key and route['model'] == model
                    and type(route['images']) is int and all(type(v) is int for v in route['group'])
                    and all(type(record['ownership'][k]) is int for k in ('rank','ordinal'))
                    and record['operands'] == first['operands']
                    and dict(visual_dispatch(route), group=[]) == common,
                    'VISUAL_REPLICA_DRIFT')
            expected = location_identity(x, site, method, record['ownership'],
                                         dict(operands=record['operands'], role=spec.role.version, dispatch=route))
            require(record.get('witness') == expected, 'VISUAL_WITNESS')
            workers.append((r, x['boot'], engine))
            witnesses.append(expected)
    digest = fingerprint(dict(launch=launch, workers=workers, witnesses=witnesses,
                              name=name, version=spec.version, gain=spec.gain, mode=spec.mode))
    return VisualTarget(name, site, model, launch, tuple(workers), tuple(census['ep']), software, digest)

def tp_inventory(census, identities, rows):
    """Validate each ordinary TP group after collecting the complete DP census.

    No activation adapter, operation ballot, cross-engine reduction or trial
    grant is created here. An idle engine must still report its full roster.
    """
    from fault_injection.b3.service_catalogue import TP_NAME
    from fault_injection.b3.service_tp_site import ordered_projection, check_replica_sites
    spec = CONTRACTS[TP_NAME]
    model = census['profile']
    groups = census['tp']
    order = [r for i in sorted(groups) for r in groups[i]]
    ids = {x['rank']: x for x in identities}
    require(len(ids) == len(identities) == len(order) and set(order) == set(ids)
            and [r['rank'] for r in rows] == order and set(census['boots']) == set(order),
            'TP_WORKERS')
    workers = {r['rank']:r for r in rows}
    software = ids[order[0]]['software']['sha256']
    require(verify_identity(census, {e:[dict(identity=ids[r],rank=r,boot=census['boots'][r])
                                       for r in groups[e]] for e in sorted(groups)}, software) == groups
            and ids[order[0]]['ep'] == census['ep'], 'TP_CENSUS')
    records, rejected = {}, []
    for r in order:
        row = workers[r]
        x = ids[r]
        require(row['engine'] == x['replica']['engine'] and row['run'] == census['run']
                and row['boot'] == x['boot'] and row['ok'] is True and row['stage'] == 'resolve',
                'TP_RESOLVE')
        record = row['sites'][TP_NAME]
        require('permit' not in record, 'TP_PERMISSION')
        if record.get('candidate_only') is not True:
            rejected.append(dict(engine=row['engine'],rank=r,reason=record['reason']))
        else:
            require(record['reason'] == 'DP2_READ_ONLY', 'TP_CANDIDATE')
            records[r] = record
    result = dict(engines=[dict(engine=e, members=groups[e]) for e in sorted(groups)],
                  rejected=rejected, control_enabled=False, calls_observed=False,
                  qualification_granted=False, candidate_only=False)
    if rejected:
        return result
    first = records[order[0]]
    witness = []
    check_replica_sites(records,tuple(groups[i] for i in sorted(groups)),ids,spec,model)
    for engine in sorted(groups):
        members = groups[engine]
        for r in members:
            x, record = ids[r], records[r]
            route = record['dispatch']
            require(ordered_projection(x, model) == census['width']
                    and record['site'] == first['site'] and record['operands'] == first['operands']
                    and route['group']==list(members),
                    'TP_REPLICA_DRIFT')
            expected = location_identity(x, record['site'], record['method'], record['ownership'],
                                         dict(operands=record['operands'],role=spec.role.version,
                                              dispatch=route))
            require(record['witness'] == expected, 'TP_WITNESS')
            witness.append([engine,r,x['boot'],expected])
        result['engines'][engine]['group_name'] = records[members[0]]['dispatch']['group_name']
    return dict(result, candidate_only=True, site=first['site'], target=fingerprint(dict(
        run=census['run'], profile=model, api_count=census['api_count'], ep=census['ep'],
        groups=[groups[i] for i in sorted(groups)], witnesses=witness, name=TP_NAME, version=spec.version,
        mode=spec.mode, gain=spec.gain)))


def _query_binding(row, identity, manifest, plan, roles):
    """Recompute the Worker closure from receipts, never from weight contents."""
    from fault_injection.b3.service_projection_binding import ROOTS, SUFFIX, stamp
    proof = row['projection_inventory']
    require(proof['profile'] == 'v41' and proof['artifact_scope'] == plan['scope']
            and proof['manifest'] == manifest and proof['executable'] is False
            and proof['calls_observed'] is proof['qualification_granted'] is False
            and fingerprint(proof['sharing']) == fingerprint(plan['sharing']), 'V41_MANIFEST')
    records = proof['records']
    logical = [(r['role'], r['layer']) for r in records]
    require(proof['declared'] == proof['selected'] == len(records) == len(roles)
            and fingerprint(logical) == fingerprint(roles), 'V41_DECLARED_ROLES')
    inventory_receipt(identity, proof)
    worker = stamp(identity)
    query = {(r['role'], r['layer']): r for r in records if r['role'] in ('query', 'index_query')}
    roots = [root for root in ROOTS if all(x['logical'] == f'{root}.{i}.' + SUFFIX[role]
                                          for (role, i), x in query.items())]
    require(query and len(roots) == 1, 'V41_QUERY_PATH')
    links = proof['attention']
    require(links['routing_observed'] is links['consumption_proven'] is
            links['qualification_granted'] is False and links['manifest'] == manifest
            and fingerprint([links['tp'], links['rank']]) == fingerprint([identity['tp'], row['rank']])
            and links['links_sha256'] == fingerprint(dict(rows=links['layers'],
                upstream=links['upstream_unresolved'], worker=worker, epoch=identity['boot'],
                manifest=manifest)), 'V41_LINK_IDENTITY')
    return proof, query, links


def _attention_edges(plan, width):
    from fault_injection.b3.service_v41_links import _readers
    cfg, sharing = plan['geometry'], plan['sharing']
    kv = _readers(sharing['kv'], 'readers')
    top = _readers(sharing['indices'], 'topk_readers')
    pivot = sharing['candidates']['source']
    heads, rem = divmod(cfg['num_attention_heads'], width)
    require(heads and not rem and cfg['index_n_heads'] > 0 and set(kv) == set(top)
            and pivot == cfg['candidate_source_layer_id'] and pivot in top.values()
            and list(dict.fromkeys(top.values())) == cfg['index_source_layer_ids']
            and list(dict.fromkeys(kv.values())) == cfg['kv_source_layer_ids'], 'V41_READER_PLAN')
    edges = {}
    for i in range(cfg['num_hidden_layers']):
        source = top.get(i)
        filtered = source is not None and source > pivot
        edges[i] = dict(layer_idx=i, compress_ratio=cfg['compress_ratios'][i],
                        kv_source_layer=kv.get(i), index_source_layer=source,
                        is_kv_source=kv.get(i)==i, is_index_source=source==i,
                        is_candidate_source=i==pivot, uses_candidate_filter=filtered,
                        candidate_producer=pivot if filtered and source==i else None)
    return heads, edges


def _query_layer(layer, edge, query, interval, index_heads):
    i = edge['layer_idx']
    require(fingerprint({k:layer[k] for k in edge}) == fingerprint(edge), 'V41_SOURCE_CHAIN')
    expected = dict(layout='replicated', heads=[0,index_heads]) if edge['is_index_source'] else None
    require(fingerprint(layer['local_heads']) == fingerprint(interval), 'V41_MAIN_PARTITION')
    require(fingerprint(layer['index_partition']) == fingerprint(expected), 'V41_INDEX_REPLICA')
    route = layer['main_route']
    require(route in ('module','cv_module','cv_quantize_matmul')
            and layer['registration'].split('.')[-4:] == ['layers',str(i),'self_attn','v41_attn'],
            'V41_READER_ROUTE')
    items = [query['query',i]]
    if edge['is_index_source']:
        items.append(query['index_query',i])
    for obj in items:
        require(obj.get('path') == obj['logical'] and obj['fused_widths'] is None
                and obj['reason'] == 'RUNTIME_READER_AND_RESTORE_UNPROVEN'
                and obj['aliases'] == [], 'V41_QUERY_STORAGE')
    require(layer['weight'] == items[0]['path'], 'V41_QUERY_OWNER')
    return dict(route=route, registration=layer['registration'],
                modules=[(x['path'], x['module'], x['method']) for x in items])


def _storage_receipt(proof, data, widths, q_width, modes):
    """Recover each expected region from a pin and the declared local shape.

    A TP slice has its own storage, and a replicated index must be backed up on
    every Worker. Only compare field schemas, never local addresses or values.
    """
    from fault_injection.b3.service_snapshot_budget import Region, inventory, OBJECT, BUDGET
    layout = data.get('layout')
    require(type(layout) is dict and data.get('layout_sha256')==fingerprint(
        dict(binding=proof['binding'],layout=layout)), 'V41_STORAGE_RECEIPT')
    regions = {'weight':[], 'weight_scale':[]}
    signature = {}
    for pin in proof['records']:
        role = pin['role']
        if role not in widths:
            continue
        path = pin['logical']
        part = layout.get(path)
        require(path==pin.get('path') and not pin['aliases'] and pin['fused_widths'] is None
                and type(part) is dict and part.get('pin')==pin['layout_sha256']
                and path not in signature, 'V41_STORAGE_PIN')
        fields = part.get('fields')
        width = widths[role]
        expected = dict(weight=q_width*width,weight_scale=2*width)
        if type(fields) is dict and 'weight_scale_fp32' in fields:
            expected['weight_scale_fp32'] = 4*width
        require(type(fields) is dict and fingerprint(fields)==fingerprint(expected),
                'V41_STORAGE_FIELDS')
        signature[path] = expected
        for label, size in expected.items():
            key = path+'.'+label
            mode = 'weight' if label=='weight' else 'weight_scale'
            dtype = {'weight':'int8','weight_scale':'bfloat16',
                     'weight_scale_fp32':'float32'}[label]
            regions[mode].append(Region(key,key,size,dtype,mode,backing=size))
    require(layout.keys()==signature.keys(), 'V41_STORAGE_PATHS')
    for mode, items in regions.items():
        expected = inventory(items,mode,(OBJECT[mode],BUDGET[mode]))
        require(fingerprint(expected)==fingerprint(modes[mode]),'V41_STORAGE_TOTALS_'+mode)
    return fingerprint(signature)


def _query_budgets(rows, cfg, heads):
    """Keep rank budgets separate. Even identical replicas need their own backup."""
    from fault_injection.b3.service_snapshot_budget import OBJECT, BUDGET
    main_width = heads*cfg['head_dim']
    index_width = cfg['index_n_heads']*cfg['index_head_dim']
    query_count = cfg['num_hidden_layers']
    index_count = len(cfg['index_source_layer_ids'])
    count = query_count + index_count
    channels = main_width*query_count + index_width*index_count
    widths = dict(query=main_width,index_query=index_width)
    schemas = set()
    reports = []
    for row in rows:
        proof = row['projection_inventory']
        data = proof.get('query_storage')
        if not data or data.get('binding')!=proof['binding'] or data.get('physical_layout_complete') is not True:
            reports.append(dict(rank=row['rank'], reason='PHYSICAL_LAYOUT_UNPROVEN'))
            continue
        modes = data['modes']
        require(data['headroom_verified'] is data['allocated'] is data['control_enabled'] is False
                and data['unresolved']==[] and set(modes)=={'weight','weight_scale'},
                'V41_QUERY_BUDGET')
        for mode, item in modes.items():
            require(item['mode']==mode and item['rank_limit']==BUDGET[mode]
                    and item['object_limit']==OBJECT[mode]
                    and type(item['resident_bytes']) is int and type(item['largest_bytes']) is int
                    and 0<item['largest_bytes']<=item['resident_bytes']
                    and item['within_scope'] is (not item['gaps'])
                    and (not item['within_scope'] or (item['largest_bytes']<=OBJECT[mode]
                         and item['resident_bytes']<=BUDGET[mode])), 'V41_QUERY_LIMITS')
        w, s = modes['weight'], modes['weight_scale']
        require(w['allocations']==w['logical']==count
                and w['resident_bytes']==channels*cfg['q_lora_rank']
                and w['largest_bytes']==max(main_width,index_width)*cfg['q_lora_rank']
                and count<=s['allocations']==s['logical']<=2*count
                and 2*channels<=s['resident_bytes']<=6*channels
                and 4*min(main_width,index_width)*(s['logical']-count)
                    <= s['resident_bytes']-2*channels
                    <= 4*max(main_width,index_width)*(s['logical']-count), 'V41_QUERY_FOOTPRINT')
        schema = _storage_receipt(proof,data,widths,cfg['q_lora_rank'],modes)
        schemas.add(schema)
        reports.append(dict(rank=row['rank'], modes=modes, fields_sha256=schema))
    require(len(schemas)<=1,'V41_DERIVATIVE_PLACEMENT')
    complete = all('modes' in r for r in reports)
    totals = ({key:sum(r['modes'][key]['resident_bytes'] for r in reports)
               for key in ('weight','weight_scale')} if complete else {})
    return dict(workers=reports, limits_only=True, allocated=False, headroom_verified=False,
                all_workers_bytes=totals, complete=complete, control_enabled=False)


def query_inventory(census, identities, rows):
    """Read-only per-layer intersection of all observed TP groups.

    The binding and link digests are local to one Worker boot. All
    engines compare logical rows, never allocator addresses or tensor bytes.
    """
    from fault_injection.b3.service_projection_plan import installed
    digest, doc = installed()
    plan = doc['models']['v41']
    cfg = plan['geometry']
    roles = sorted((r['role'], i) for r in plan['families'] for i in r['layers'])
    groups = census['tp']
    members = [r for i in sorted(groups) for r in groups[i]]
    width = census['width']
    require(census['profile']=='v41' and len(members)==len(set(members))==len(identities)==len(rows)
            and groups and all(len(g)==width for g in groups.values()) and set(census['boots'])==set(members),
            'V41_ROSTER')
    heads, edges = _attention_edges(plan, width)
    errors, bound, witnesses = {}, {}, []
    for n, (rank, worker, row) in enumerate(zip(members, identities, rows, strict=True)):
        engine, slot = divmod(n, width)
        require(row['rank']==worker['rank']==rank and row['engine']==engine
                and row['run']==census['run'] and row['boot']==worker['boot']==census['boots'][rank]
                and worker['tp']==groups[engine] and worker['ep']==census['ep'], 'V41_RESOLVE')
        proof, query, links = _query_binding(row, worker, digest, plan, roles)
        interval = [slot*heads,(slot+1)*heads]
        witnesses.append(dict(rank=rank, engine=engine, boot=row['boot'], main_heads=interval,
                              binding=proof['binding'], links=links['links_sha256']))
        layers = {r['layer_idx']:r for r in links['layers']}
        require(len(layers)==len(links['layers']) and layers.keys()<=edges.keys()
                and all(type(k) is int for k in layers), 'V41_DUPLICATE_LAYER')
        for i, edge in edges.items():
            try:
                require(i in layers and str(i) not in links['unresolved'], 'V41_LOCAL_UNRESOLVED')
                require(str(i) not in links['upstream_unresolved'], 'V41_UPSTREAM_UNRESOLVED')
                fact = _query_layer(layers[i], edge, query, interval, cfg['index_n_heads'])
                require(bound.setdefault(i,fact)==fact, 'V41_READER_DISAGREEMENT')
            except ValueError as exc:
                errors.setdefault(i, []).append(dict(rank=rank, reason=str(exc)))
    # Missing publishers also invalidate all dependent layers, even if an
    # inconsistent receipt claims those readers are locally intact.
    for i, edge in edges.items():
        sources = {edge['kv_source_layer'], edge['index_source_layer']}
        if edge['uses_candidate_filter']:
            sources.add(cfg['candidate_source_layer_id'])
        missing = sorted((sources-{i}).intersection(errors))
        if missing:
            errors.setdefault(i, []).append(dict(upstream=missing, reason='V41_SOURCE_UNAVAILABLE'))
    valid = sorted(edges.keys()-errors.keys())
    try:
        storage = _query_budgets(rows, cfg, heads)
    except (KeyError, ValueError, AttributeError, TypeError) as exc:
        storage = dict(complete=False, control_enabled=False, reason=str(exc)[:120])
    return dict(manifest=digest, artifact_scope=plan['scope'], workers=witnesses, storage=storage,
                bound_layers=valid, unresolved={str(i):e for i,e in errors.items()},
                index_sources=[i for i in valid if edges[i]['is_index_source']],
                replicated_index_heads=cfg['index_n_heads'], sharing=plan['sharing'],
                local_readers=[dict(**edges[i], **bound[i]) for i in valid],
                candidate_only=bool(valid), complete=len(valid)==len(edges),
                calls_observed=False, control_enabled=False, qualification_granted=False)

def _whole_layer(data,rank,engine,tp,ep):
    """Only fresh, explicit evidence can bind a route. Preserve old slot inventories."""
    from fault_injection.b3.service_expert_ownership import natural
    fact=data.get('topology')
    if fact is None:
        return None
    column=tp[engine].index(rank)
    width=fact['sp_size']
    sp=data['sp']
    require(fingerprint(fact)==fingerprint(dict(service_tp=list(tp[engine]),
            source_dp=[g[column] for g in (tp[i] for i in range(len(tp)))],expert_tp=1,expert_tp_rank=0,
            ep_rank=ep.index(rank),ep_size=len(ep),sp=sp,sp_size=width))
            and (width is None or natural(width) and width>0),'EP_LAYER_TOPOLOGY')
    return width if type(sp) is bool and width==(len(tp[engine]) if sp else 1) else None


def expert_inventory(census, identities, rows, *, prior=None):
    """Join the pinned local slot lists in EP order, independent of TP/engine order.

    Only assess a nonredundant linear placement. The read-only observation
    cannot establish dispatcher order, actual consumption or the current owner
    of a later write. Different policies retain a per-layer diagnostic.
    """
    from fault_injection.b3.service_expert_ownership import Placement, natural
    from fault_injection.b3.service_projection_plan import installed

    manifest, doc = installed()
    profile = census['profile']
    plan = doc['models'][profile]
    geometry = plan['geometry']
    counts=[geometry[k] for k in ('num_experts','n_routed_experts') if k in geometry]
    require(len(counts)==1 and natural(counts[0]) and counts[0]>0,'EP_EXPERT_GEOMETRY')
    count=counts[0]
    from fault_injection.b3.service_model_manifest import service
    selected=service()
    capabilities=selected.locations['capabilities'] if selected else {}
    families=[x for x in plan['families']
              if capabilities.get(x['role'],x['role'])=='experts']
    layouts={'ep_owner':'W8A8_DYNAMIC','ep_owner_packed_int4':'W4A8_DYNAMIC'}
    require(families and all(layouts.get(x['partition'])==x['format'] for x in families),
            'EP_EXPERT_LAYOUT')
    encoding, = {x['format'] for x in families}
    layers = sorted(i for x in families for i in x['layers'])
    require(layers and len(set(layers))==len(layers),'EP_DECLARED_LAYERS')
    ep = census['ep']
    tp = census['tp']
    require(isinstance(tp,(list,tuple)) or
            isinstance(tp,dict) and all(map(natural,tp)) and set(tp)==set(range(len(tp))),
            'EP_ROSTER')
    teams=tuple(tp[i] for i in range(len(tp)))
    members = [rank for team in teams for rank in team]
    require(teams and all(len(g)==len(teams[0])>0 for g in teams) and len(set(ep))==len(ep)==len(members)
            and all(map(natural,members)) and all(map(natural,ep))
            and set(ep)==set(members),'EP_ROSTER')
    engines={rank:engine for engine,team in enumerate(teams) for rank in team}
    roots = []
    tables = {}
    for rank, identity, row in zip(members,identities,rows,strict=True):
        engine=engines[rank]
        group=identity['replica']
        column=tp[engine].index(rank)
        require(rank==row['rank']==identity['rank'] and row['run']==census['run']
                and row['boot']==identity['boot']==census['boots'][rank]
                and identity['ep']==ep and identity['tp']==tp[engine]
                and natural(row['engine']) and row['engine']==group['engine']==engine
                and group['dp']==[team[column] for team in teams]
                and group['profile']==identity['profile']==profile,'EP_WORKER')
        report = row['projection_inventory']
        proof = inventory_receipt(identity,report)
        facts = report.get('expert_slots') or {}
        data = {k:v for k,v in facts.items() if k!='sha256'}
        require(proof['manifest']==manifest and proof['scope']==plan['scope']
                and facts.get('sha256')==fingerprint(data)
                and natural(data['rank']) and data['rank']==rank and data['boot']==row['boot']
                and data['ep']==ep and all(map(natural,data['ep']))
                and data['binding']==proof['binding'] and data['encoding']==encoding
                and data['expert_count']==count, 'EP_PIN_'+str(rank))
        roles={f['role'] for f in families}
        rows_for_role=[r for r in report['records'] if r['role'] in roles]
        declared={r['layer']:r for r in rows_for_role}
        require(len(declared)==len(rows_for_role),'EP_DUPLICATE_OWNER')
        require(sorted(declared)==[f['layer'] for f in data['layers']]==layers
                and all(natural(f['layer']) for f in data['layers']), 'EP_LAYER_SET')
        tables[rank] = {f['layer']:(f,declared[f['layer']]) for f in data['layers']}
        roots.append(dict(rank=rank,boot=row['boot'],binding=proof['binding'],digest=facts['sha256']))
    if prior is not None:
        require(prior.get('workers')==roots,'EP_PLACEMENT_DRIFT')

    epoch = fingerprint(dict(service=census['run'],workers=roots,ep=ep,policy='dense-static'))
    ref = Placement.contiguous(epoch=epoch,members=ep,experts=count)
    expected = dict(zip(ep,ref.slots,strict=True))
    from fault_injection.b3.service_expert_domain import verify_sizes
    from collections import Counter
    storage={r:Counter() for r in ep}
    fields_checked=[]
    field_gaps={}
    checked, unresolved = [], {}
    for layer in layers:
        observations, gaps, layouts = [], [], set()
        widths=set()
        for rank in ep:
            data, recorded = tables[rank][layer]
            try:
                require(not data.get('reason') and recorded.get('path') and not recorded['aliases'],
                        data.get('reason') or 'EP_MISSING_OR_ALIASED')
                slots = data['slots']
                ids = data['physical_ids']
                require(natural(slots) and slots==len(ids)==len(expected[rank])
                        and all(natural(i) and i<count for i in ids) and len(set(ids))==slots,
                        'EP_SLOT_IDS')
                form = data['storage_form']
                require(natural(data['intermediate']) and data['intermediate']>0
                        and data['hidden']==geometry['hidden_size']
                        and (data['sp'] is None or type(data['sp']) is bool)
                        and (form=='packed_w4' if encoding=='W4A8_DYNAMIC' else
                             encoding=='W8A8_DYNAMIC' and form in ('mega_views','stacked','listed')),
                        'EP_REPRESENTATION')
                widths.add(_whole_layer(data,rank,engines[rank],tp,ep))
                layouts.add((form,data['intermediate'],data['sp'],recorded['method']))
                mapping = [-1]*count
                for slot, physical in enumerate(ids):
                    mapping[physical] = slot
                require(tuple(ids)==expected[rank],'EP_OWNER_LOCATION')
                observations.append(dict(epoch=epoch,ep=ep,rank=rank,mapping=mapping,slots=slots))
            except (KeyError,TypeError,ValueError) as exc:
                gaps.append(dict(rank=rank, reason=str(exc)[:120]))
        if gaps:
            unresolved[str(layer)]=gaps
            continue
        if len(layouts)!=1:
            unresolved[str(layer)]=[dict(reason='EP_ROLE_DRIFT')]
            continue
        placement = Placement.verify(epoch=epoch,members=ep,placements=expected,
                observations=observations,physical_to_logical=ref.physical_to_logical,experts=count)
        form, width, sp, method = layouts.pop()
        sp_size=next(iter(widths)) if len(widths)==1 else None
        checked.append(dict(layer=layer,placement=placement.identity,storage_form=form,
                            intermediate=width,sp=sp,method=method,sp_size=sp_size,
                            routing_layout_verified=sp_size is not None))
        # An old archive may prove owner mapping but lack physical measurements.
        # Do not infer a single byte for it solely from geometry or slot count.
        measures={}
        gaps=[]
        for rank in ep:
            fact=tables[rank][layer][0]
            try:
                require('operands' in fact and 'field_reason' not in fact,
                        fact.get('field_reason') or 'EP_NO_FIELDS')
                measures[rank]=verify_sizes(fact)
            except (TypeError,ValueError,KeyError) as exc:
                gaps.append(dict(rank=rank,reason=str(exc)[:120]))
        if not gaps and len({fingerprint(tables[r][layer][0]['operands']) for r in ep})!=1:
            gaps.append(dict(reason='EP_FIELD_LAYOUT_DRIFT'))
        if gaps:
            field_gaps[str(layer)]=gaps
            continue
        fields_checked.append(layer)
        for rank,counts in measures.items():
            storage[rank].update(counts)
    fields=dict(layers=fields_checked,unresolved=field_gaps,complete=len(fields_checked)==len(layers),
                logical_projections=3*count*len(fields_checked),
                by_owner=[dict(rank=r,**storage[r]) for r in ep] if fields_checked else [],
                actual_writes=None,actual_consumption=None)
    return dict(workers=roots,manifest=manifest,encoding=encoding,declared=len(layers),operands=fields,
                ordered_tp=[list(g) for g in teams],ordered_ep=list(ep),
                checked=checked,unresolved=unresolved,complete=not unresolved,
                physical_slots=[dict(rank=r,physical_ids=list(expected[r])) for r in ep] if checked else [],
                actual_dispatch=None,consumption_proven=False,recovery_proven=False,
                qualification_granted=False,control_enabled=False)

def expert_proposals(census, identities, rows, reports, *, operation, name, layers=None):
    """Cross-check resident proposals against both engines and all EP owners.

    The projections of one local expert are never counted again for its TP or
    DP peers. This check does not decide whether a field may actually be written.
    """
    from fault_injection.b3.service_snapshot_ownership import Owners
    from fault_injection.b3.service_expert_ownership import natural
    from fault_injection.b3.service_expert_domain import verify_sizes
    from collections import Counter
    from string import hexdigits
    owners=Owners.bind(census,identities)
    scope=expert_inventory(census,identities,rows)
    from fault_injection.b3.service_expert_domain import proposal_spec
    require(type(operation) is str and operation and len(reports)==len(owners.members),'EP_PROPOSALS')
    contract,bits=proposal_spec(name,scope['encoding'])
    weight=contract.mode=='weight'
    kind='weight' if weight else 'scale'
    known=scope['operands']['layers']
    selected=known if layers is None else layers
    require(type(selected) in (tuple,list) and selected and all(map(natural,selected))
            and list(selected)==sorted(set(selected)) and set(selected)<=set(known)
            and (layers is not None or scope['operands']['complete'] is True),'EP_LAYER_SCOPE')
    stamps=[]
    by_rank=[]
    seen=set()
    for party,site,root,rank in zip(reports,rows,scope['workers'],owners.members,strict=True):
        payload={k:v for k,v in party.items() if k!='sha256'}
        require(party['sha256']==fingerprint(payload) and party['run']==owners.service
                and party['operation']==operation and natural(party['rank']) and party['rank']==rank==root['rank']
                and party['boot']==root['boot'] and party['binding']==root['binding']
                and party['inventory']==root['digest'] and party['manifest']==scope['manifest']
                and party['encoding']==scope['encoding'] and party['name']==name and party['mode']==contract.mode
                and type(party['gain']) is type(contract.gain) and party['gain']==contract.gain
                and party['version']==contract.version and party['all_expert_layers'] is (layers is None)
                and party['write_authorized'] is False and party['actual_consumption'] is None
                and [r['layer'] for r in party['records']]==list(selected),'EP_PROPOSAL_IDENTITY')
        facts=site['projection_inventory']['expert_slots']
        per_layer={r['layer']:r for r in facts['layers']}
        counts=Counter()
        for row in party['records']:
            layer=row['layer']
            fact=per_layer[layer]
            ids=fact['physical_ids']
            require(natural(layer) and row['physical_ids']==ids and all(map(natural,row['physical_ids']))
                    and set(row['fields'])=={'w13','w2'},'EP_PROPOSAL_SLOTS')
            verify_sizes(fact)
            for expert in ids:
                require((layer,expert) not in seen,'EP_PROPOSAL_DUPLICATE')
                seen.add((layer,expert))
            for role,fields in row['fields'].items():
                info=fact['operands'][role]
                require(len(fields)==info[kind+'_objects'] and sum(v['nbytes'] for v in fields.values())
                        ==info[kind+'_bytes'],'EP_PROPOSAL_SIZE')
                # A same-sized replacement, missing mirror or duplicate list
                # must fail even if every reported digest is well formed.
                listed=fact['storage_form']=='listed'
                base=role+'_weight'
                sizes={}
                c=2*fact['intermediate'] if role=='w13' else fact['hidden']
                if weight:
                    require((bits==4)==(fact['storage_form']=='packed_w4'),'EP_PROPOSAL_ENCODING')
                    codes=c*(fact['hidden'] if role=='w13' else fact['intermediate'])
                    sizes[base]=codes*bits//8
                elif fact['storage_form']=='packed_w4':
                    sizes[base+'_scale']=c*8
                else:
                    if not listed or role=='w2':
                        sizes[base+'_scale']=c*2
                    if info['fp32']:
                        sizes[base+'_scale_fp32']=c*4
                    if info['fused']:
                        sizes['fused_'+('w1' if role=='w13' else 'w2')+'_scale']=c*8
                if listed:
                    expected={k+'_list.'+str(i):v for k,v in sizes.items() for i in range(len(ids))}
                else:
                    expected={k:v*len(ids) for k,v in sizes.items()}
                require(set(fields)==set(expected),'EP_PROPOSAL_KEYS')
                for key,item in fields.items():
                    length=item['nbytes']
                    require(natural(length) and length==expected[key] and all(type(item[k]) is str
                            and len(item[k])==64 and all(d in hexdigits[:16] for d in item[k])
                            for k in ('before','target')),'EP_PROPOSAL_DIGEST')
                    if weight:
                        require(natural(item['bits']) and item['bits']==bits
                                and type(item['gain']) is int and item['gain']==contract.gain
                                and natural(item['eligible']) and item['eligible']==length*(8//bits)
                                and natural(item['changed']) and item['changed']<=item['eligible']
                                and item['selected']=='all'
                                and (item['before']==item['target'])==(item['changed']==0)
                                and natural(item['largest_block']) and 0<item['largest_block']<=65536,
                                'EP_PROPOSAL_CODE')
                        counts['eligible_codes']+=item['eligible']
                        counts['changed_codes']+=item['changed']
                    else:
                        require(item['before']!=item['target'] and natural(item['elements'])
                                and item['elements']==c*(1 if listed else len(ids)),'EP_PROPOSAL_SCALE')
                    counts['objects']+=1
                    counts['bytes']+=length
        stamps.append(party['sha256'])
        by_rank.append(dict(rank=rank,**counts))
    count=rows[0]['projection_inventory']['expert_slots']['expert_count']
    require(len(seen)==len(selected)*count,'EP_PROPOSAL_COVERAGE')
    return dict(operation=operation,by_rank=by_rank,manifest=scope['manifest'],name=name,
                routing_layers=[(r['layer'],r['sp'],r['sp_size']) for r in scope['checked']
                                if r['layer'] in selected and r['routing_layout_verified']],
                all_expert_layers=layers is None,logical_projections=3*len(seen),
                group_sha256=fingerprint(stamps),write_authorized=False,recovery_proven=False,
                qualification_granted=False,actual_consumption=None)

@dataclass(frozen=True)
class ExpertWriteGroup:
    """Ordered, same-generation agreement on the proposed physical writes.

    This is immutable scope evidence only. It has no activation, traffic,
    recovery or release interface. Membership is in service receipt order,
    not a sorting of the EP group or a list of local executor ordinals.
    """
    operation: str
    service: str
    bindings: tuple
    logical_projections: int
    name: str
    gather: tuple | None = None
    restart_key: tuple | None = None
    routing: tuple | None = None
    writers: tuple = ()
    encoding: str | None = None

    @property
    def digest(self):
        value=(self.operation,self.service,self.bindings,self.logical_projections,self.name,self.gather)
        if self.routing is not None:
            value+=('EP_ROSTERS_V1',self.routing,self.writers,self.encoding)
        if self.restart_key is not None:
            value+=('RESTART_REQUIRED',self.restart_key)
        return fingerprint(value)

    @classmethod
    def review(cls,census,identities,rows,proposals,*,operation,layers=None,name=None):
        from fault_injection.b3.service_projection_binding import stamp
        from fault_injection.b3.service_expert_scale_write import SCALE_NAME
        name=SCALE_NAME if name is None else name
        report=expert_proposals(census,identities,rows,proposals,operation=operation,
                                name=name,layers=layers)
        owners=[]
        for identity,party,count,site in zip(identities,proposals,report['by_rank'],rows,strict=True):
            facts=site['projection_inventory']['expert_slots']
            slots={r['layer']:r for r in facts['layers']}
            extents=[]
            for entry in party['records']:
                fact=slots[entry['layer']]
                operands=fact['operands'].values()
                fields=entry['fields']
                if party['mode']=='weight':
                    size=sum(p['weight_bytes'] for p in operands)
                    copies=sum((v['nbytes']+65535)//65536 for group in fields.values()
                               for v in group.values())
                    changes=sum(v['changed'] for group in fields.values() for v in group.values())
                else:
                    size=sum(p['scale_bytes'] for p in operands)
                    # A listed operand is already one slot. Dense fields have
                    # one physical writer but are copied in expert-sized pieces.
                    copies=sum(p['scale_objects'] for p in operands)
                    if fact['storage_form']!='listed':
                        copies*=fact['slots']
                    changes=None
                extents.append((entry['layer'],fingerprint(fields),size,copies,changes))
            owners.append((identity['rank'],identity['boot'],stamp(identity),party['sha256'],
                           party['binding'],count['bytes'],tuple(extents)))
        # A tensor proposal can be valid on more topologies than this
        # reader. Never infer AllGather from EP membership or group size.
        gather=None
        if (owners and census['width']==1 and census['profile']=='q4'
                and proposals[0]['encoding']=='W4A8_DYNAMIC'
                and all(row['sp'] is False for site in rows
                        for row in site['projection_inventory']['expert_slots']['layers']
                        if row['layer'] in {x[0] for x in owners[0][-1]})):
            from fault_injection.b3.service_projection_plan import installed, UNITS
            geometry=installed()[1]['models'][census['profile']]['geometry']
            targets=tuple(tuple(tuple(fingerprint([(key,info['target']) for key,info in
                                                   entry['fields'][role].items()])
                                      for role in ('w13','w2')) for entry in party['records'])
                          for party in proposals)
            gather=(tuple(census['ep']),geometry['num_experts'],geometry['num_experts_per_tok'],
                    UNITS[proposals[0]['mode']],targets)
        from fault_injection.b3.service_projection_plan import installed
        geometry=installed()[1]['models'][census['profile']]['geometry']
        tp=tuple(tuple(census['tp'][i]) for i in range(len(census['tp'])))
        routing=(tp,tuple(census['ep']),rows[0]['projection_inventory']['expert_slots']['expert_count'],
                 geometry['num_experts_per_tok'],tuple(report['routing_layers']))
        from fault_injection.b3.service_expert_ownership import writer_layout
        return cls(operation,proposals[0]['run'],tuple(owners),report['logical_projections'],name,
                   gather,routing=routing,writers=tuple(map(writer_layout,proposals)),
                   encoding=proposals[0]['encoding'])

    def reconcile_columns(self,applied,workers):
        """Completed reports, in the original service member and layer order."""
        from .service_ep_column_call import reconcile_columns
        return reconcile_columns(self,applied,workers)

    def reconcile_gather_calls(self,applied,reports,*,layer,step):
        """Verify raw observed W4 calls, not pre-labelled source or return rows."""
        from .service_ep_gather_step import review
        return review(self,applied,reports,layer=layer,step=step)

    def reconcile_step(self,applied,reports,*,layer,step):
        """After a completed dispatch only. No writes or new Worker RPC here."""
        from fault_injection.b3.service_expert_exchange import step as check
        return check(self,applied,reports,layer=layer,step=step)

    def check(self,identity,operation,proposal):
        from fault_injection.b3.service_projection_binding import stamp
        key=(identity['rank'],identity['boot'],stamp(identity),proposal)
        require(self.operation==operation and self.service==identity['replica']['run'] and
                sum(row[:4]==key for row in self.bindings)==1,'EP_SCALE_MEMBER')

    def reconcile(self,receipts,*,phase):
        """Check the entire set, including idle owners. Preserve unknown outcomes."""
        from fault_injection.b3.service_expert_ownership import natural
        installed=phase=='applied'
        require(phase in ('ready','applied') and len(receipts)==len(self.bindings),'EP_SCALE_GROUP')
        from string import hexdigits
        def digest(value):
            return type(value) is str and len(value)==64 and all(c in hexdigits[:16] for c in value)
        total=0
        writes=0
        group=self.digest
        require(type(receipts) in (list,tuple) and all(type(r) is dict for r in receipts),
                'EP_SCALE_GROUP')
        votes=[r.get('prepared') for r in receipts]
        require(all(map(digest,votes)) and len(set(votes))==len(votes),
                'EP_SCALE_RECEIPT')
        ballot=fingerprint((group,votes))
        for member,(entry,r) in enumerate(zip(self.bindings,receipts,strict=True)):
            rank,boot,_,proposal,binding,size,layers=entry
            # A complete field of already saturated codes yields zero writes.
            # It must still be inspected and accounted for by its owner.
            affected=installed and any(x[-1] is None or x[-1]>0 for x in layers)
            require(r['phase']==phase and r['group']==group and r['operation']==self.operation
                    and r['boot']==boot and natural(r['rank']) and r['rank']==rank
                    and r['proposal']==proposal and r['binding']==binding
                    and r['ballot']==(ballot if installed else None)
                    and natural(r['copies']) and natural(r['attempted']) and r['attempted']==r['copies']
                    and (r['copies']>0)==affected and r['recovery_required'] is affected
                    and r['actual_consumption'] is None and r['recovery_proven'] is False,
                    'EP_SCALE_RECEIPT')
            if installed:
                proof=r['layers']
                actual=[]
                for p in proof:
                    changes=p.get('changed_codes')
                    untouched=p.get('unchanged_blocks',0)
                    require(natural(p['slot_copies']) and natural(untouched)
                            and (changes is None and not untouched or natural(changes)
                                 and bool(changes)==bool(p['slot_copies'])),'EP_CODE_BLOCK_COUNT')
                    actual.append((p['layer'],p['proposal'],p['bytes_verified'],
                                   p['slot_copies']+untouched,changes))
                require(digest(r.get('applied_binding')) and tuple(actual)==layers
                        and all(natural(p['layer']) and natural(p['bytes_verified'])
                                and natural(p['slot_copies']) and digest(p.get('protected'))
                                and p['recovery_proven'] is False and p['actual_consumption'] is None
                                for p in proof)
                        and sum(p['slot_copies'] for p in proof)==r['copies']
                        and sum(p['bytes_verified'] for p in proof)==size,'EP_SCALE_GROUP_EXTENT')
                from fault_injection.b3.service_expert_ownership import slot_coverage
                for layout,p in zip(self.writers[member],proof,strict=True):
                    slot_coverage(layout,p,self.routing[2]//len(self.bindings))
                total+=size
                writes+=r['copies']
        return dict(group=self.digest,phase=phase,ballot=ballot,logical_projections=self.logical_projections,
                    bytes_verified=total,actual_copies=writes,recovery_required=bool(writes),write_authorized=False,
                    recovery_proven=False,actual_consumption=None)

    def with_restart(self,ctx):
        """Bind a terminal recovery policy before the first preparation vote.

        This creates no permission to write, restart or reopen the service.
        Existing ballots cannot be converted to a different policy.
        """
        from dataclasses import replace
        from .service_transition_evidence import Transition
        require(type(ctx) is Transition and ctx.action=='enable' and ctx.affects_cache
                and not ctx.external and ctx.ranks==tuple(x[0] for x in self.bindings)
                and ctx.service==self.service and self.restart_key is None,
                'EP_RESTART_SCOPE')
        if self.gather is None:
            self.column_placement()
        else:
            self.gather_placement()
        return replace(self,restart_key=(ctx.service,ctx.owner,ctx.generation,self.name,ctx.prefix))

    def check_stop(self,ctx,operation):
        from .service_transition_evidence import Transition
        require(type(ctx) is Transition and ctx.action=='disable' and ctx.affects_cache
                and not ctx.external and ctx.ranks==tuple(x[0] for x in self.bindings)
                and self.restart_key==(ctx.service,ctx.owner,ctx.generation,self.name,ctx.prefix)
                and type(operation) is str and operation and operation!=self.operation,
                'EP_STOP_GENERATION')

    def stopped(self,applied,receipts,*,ctx,operation):
        """Require a second readback for every owner after reader removal.

        This accounts for the old generation only. Successful stop always
        leaves the service isolated with its mutated weights still resident.
        """
        self.check_stop(ctx,operation)
        installed=self.reconcile(applied,phase='applied')
        require(type(receipts) in (tuple,list) and len(receipts)==len(self.bindings),
                'EP_STOP_INCOMPLETE')
        members=[]
        for old,row in zip(applied,receipts,strict=True):
            expected=self.stop_record(old,ctx=ctx,operation=operation)
            require(type(row) is dict and fingerprint(row)==fingerprint(expected),
                    'EP_STOP_RECEIPT')
            members.append((row['rank'],row['boot']))
        return dict(code='RESTART_REQUIRED',exit_code=5,operation=operation,
                    service=self.service,generation=ctx.generation,group=self.digest,
                    ballot=installed['ballot'],members=members,receipts=fingerprint(receipts),
                    restart_required=True,stop_proven=True,recovery_required=True,
                    recovery_proven=False,traffic_released=False,qualification_granted=False,
                    counts_as_online_clean=False)

    def stop_record(self,readback,*,ctx,operation):
        self.check_stop(ctx,operation)
        return dict(rank=readback['rank'],boot=readback['boot'],group=self.digest,
                    decision=readback['ballot'],operation=operation,enable=self.operation,
                    readback=fingerprint(readback),hooks=0,synchronized=True,
                    restart_required=True,recovery_required=True,recovery_proven=False,
                    release_allowed=False)

    def column_placement(self):
        """Non-SP W4 sites on the observed TP grid. This does not establish a call."""
        from fault_injection.b3.service_expert_ownership import Placement, natural
        require(self.routing is not None and self.encoding=='W4A8_DYNAMIC' and self.gather is None
                and len(self.bindings)==len(self.writers)>0,'EP_COLUMN_SCOPE')
        tp,ep,count,k,layouts=self.routing
        members=tuple(x[0] for x in self.bindings)
        layers=tuple(x[0] for x in self.bindings[0][-1])
        require(tp and all(len(team)==len(tp[0])>1 for team in tp)
                and members==tuple(r for g in tp for r in g) and set(ep)==set(members) and len(ep)==len(set(ep))==len(members)
                and all(map(natural,ep+members)) and natural(k) and 0<k<=count
                and layers and len(set(layers))==len(layers) and all(map(natural,layers))
                and all(tuple(x[0] for x in b[-1])==layers for b in self.bindings)
                and all(len(w)==len(layers) for w in self.writers)
                and fingerprint(layouts)==fingerprint([(i,False,1) for i in layers]),
                'EP_COLUMN_LAYOUT')
        epoch=fingerprint(dict(run=self.service,ep=ep,policy='dense-static',count=count))
        return Placement.contiguous(epoch=epoch,members=ep,experts=count)

    def gather_placement(self):
        from fault_injection.b3.service_expert_ownership import Placement
        require(self.gather is not None,'EP_NO_GATHER_PROOF')
        ep,count,_,_,_=self.gather
        epoch=fingerprint(dict(run=self.service,ep=ep,policy='dense-static',count=count))
        return Placement.contiguous(epoch=epoch,members=ep,experts=count)

    def reconcile_gather(self,applied,by_layer):
        """Join W4 grouped arguments with both real DP sources after the step.

        Retain separate counts for routed slots, slot-local changes and
        opaque physical order. No numerical effect is inferred from an edit.
        """
        from fault_injection.b3.service_expert_join import summarize, read_link
        from fault_injection.b3.service_expert_exchange import _digest
        from fault_injection.b3.service_expert_ownership import natural
        writes=self.reconcile(applied,phase='applied')
        placement=self.gather_placement()
        _,_,k,unit,fields=self.gather
        group=[b[0] for b in self.bindings]
        layers=[x[0] for x in self.bindings[0][-1]]
        require(type(by_layer) in (list,tuple) and len(by_layer)==len(layers),'EP_READ_LAYERS')
        results=[]
        sources=None
        for index,(layer,reports) in enumerate(zip(layers,by_layer,strict=True)):
            require(len(reports)==len(group),'EP_READ_ROSTER')
            for binding,report,targets,evidence in zip(self.bindings,reports,fields,applied,strict=True):
                rank,boot,_,proposal,_,_,_=binding
                require(natural(report['rank']) and report['rank']==rank and report['boot']==boot
                        and report['group']==self.digest and report['decision']==writes['ballot']
                        and natural(report['layer']) and report['layer']==layer,'EP_READ_ORIGIN')
                expected=[dict(layer=layer,rank=rank,role=role,branch=branch,
                               unit=unit,source=binding[-1][index][1],owner_proposal=proposal,
                               decision=writes['ballot'],
                               delta_link=fingerprint(evidence['layers'][index]['slot_deltas']),
                               writer_count=1,arguments=1,receipt=target,
                               eligible_rows=None,actual_consumption=None)
                          for (role,branch),target in zip((('w13','w4_swiglu'),('w2','w4_gmm')),
                                                         targets[index],strict=True)]
                for r in report['records']:
                    require(fingerprint(r['physical_reads'])==fingerprint(expected)
                            and r['read_link']==read_link(r),'EP_READ_LINK')
                # Detailed records are an optional prefix. Bind the live pair
                # of GMM readers to this ballot even when no sample was kept.
                if 'stream' in report:
                    state=report['stream']
                    require(isinstance(state,dict) and state.get('generation')==writes['ballot'],
                            'EP_READ_GENERATION')
                    if report['steps']:
                        require(fingerprint(state.get('reads'))==fingerprint(expected),'EP_READ_LINK')
                        require(_digest(state.get('schedule')),'EP_READ_SCHEDULE')
                    else:
                        require(state.get('reads') is None,'EP_READ_LINK')
            # Recheck the signed destination order, mask, both source
            # frames, final combine and the return to each local engine.
            summary=summarize(reports,placement,group,k=k)
            # Compare the full per-source axis across layers, not the selected
            # expert IDs or dispatch counts, which may differ by layer.
            frames=fingerprint([([r['frame'] for r in x['records']],
                    [x['stream'][k] for k in ('completed','schedule','tokens','local_tokens','physical_rows')]
                    if 'stream' in x else None) for x in reports])
            require(sources is None or sources==frames,'EP_READ_SCHEDULE')
            sources=frames
            from fault_injection.b3.service_expert_ownership import slot_coverage,operand_slots
            for idx,(rank,row) in enumerate(zip(group,summary,strict=True)):
                slots=placement.slots[placement.members.index(rank)]
                fields_here=self.writers[idx][index]
                delta=slot_coverage(fields_here,applied[idx]['layers'][index],len(slots))
                changed={}
                for role,branch,layout in zip(('w13','w2'),('w4_swiglu','w4_gmm'),fields_here,strict=True):
                    _,flags=operand_slots(layout,delta,branch,role,unit,len(slots))
                    selected=[flags[slots.index(x)] for x in row['experts_seen']]
                    changed[role]=dict(changed=selected.count(True),unchanged=selected.count(False),
                                       unresolved=selected.count(None))
                results.append(dict(rank=rank,layer=layer,steps=row['steps'],
                                    active_pairs=row['active_pairs'],from_peer=row['from_peer'],
                                    remote_to_idle=row['remote_to_idle'],experts_seen=row['experts_seen'],
                                    orders=row['orders_sha256'],read_steps=row['active_steps'],
                                    retained_steps=len(row['records']),sample_complete=len(row['records'])==row['steps'],
                                    dispatch_steps=row.get('dispatch_steps',len(row['active_steps'])),
                                    bound_reads=2*row['completed_steps'],
                                    routed_reads=row['readers'],changed_slots=changed))
        return dict(writes,readers=results,placement=placement.identity,
                    business_pairs=sum(x['active_pairs'] for x in results),
                    all_owners_routed=all(x['active_pairs']>0 for x in results),
                    qualification_granted=False)

ExpertScaleGroup = ExpertWriteGroup
