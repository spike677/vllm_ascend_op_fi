"""Read installed DP2 discovery files locally. No service connection or grant."""
from hashlib import sha256
import json
from pathlib import Path
import re

from .b3_display import bound_locations
from .service_replicas import merge_views, natural, require
from fault_injection.b3.environment import fingerprint


def _unique(pairs):
    record = {}
    for key, value in pairs:
        require(key not in record, 'DUPLICATE_FIELD')
        record[key] = value
    return record


def _inventory(identity, report):
    """Reconcile the reported physical references without inspecting user weights."""
    from fault_injection.b3.service_projection_binding import stamp

    records = report['records']
    require(report['profile'] == identity['profile'] and report['executable'] is False
            and report['calls_observed'] is False and report['qualification_granted'] is False
            and all(natural(report[k]) for k in ('declared', 'selected', 'referenced', 'modules'))
            and len(records) == report['selected'] == report['declared'] > 0, 'INVENTORY_SCOPE')
    roles = [(r['role'], r['layer']) for r in records]
    require(all(isinstance(k, str) and k and natural(layer) for k, layer in roles)
            and len(set(roles)) == len(records), 'INVENTORY_ROLES')
    selection = fingerprint(dict(plan=report['manifest'], profile=report['profile'],
                                 scope=report['artifact_scope'], roles=sorted(roles)))
    require(selection == report['selection'] and
            fingerprint(dict(epoch=identity['boot'], identity=stamp(identity),
                             selection=selection, records=records)) == report['binding'],
            'INVENTORY_BINDING')
    paths = [r['path'] for r in records if 'path' in r]
    require(all(isinstance(path, str) and path for path in paths)
            and all('path' in r or r.get('reason') for r in records)
            and len(paths) == report['referenced'] and len(set(paths)) == report['modules'],
            'INVENTORY_COUNTS')
    # One physical object can represent several logical readers. Do not
    # expand that into a claim about what any particular variant can write.
    keys = ('role','layer','logical','path','method','fused_widths','reason')
    return dict(selection=selection, manifest=report['manifest'], binding=report['binding'],
                referenced=len(paths), modules=len(set(paths)),
                declared=len(records), scope=report['artifact_scope'],
                records=[{k:r[k] for k in keys if k in r} for r in records])


def _site(rank, fact, report, tp):
    reason = fact['reason']
    require(type(reason) is str and reason and 'permit' not in fact, 'SITE_AUTHORITY')
    if reason == 'READ_ONLY_PROJECTION_INVENTORY':
        require(report and fact.get('candidate_only') is False and
                all(report[k] == fact[k] for k in ('manifest','selection','binding','declared','referenced')),
                'INVENTORY_LINK')
        return dict(stage='inventory', reason=reason, selection=report['selection'], paths=[])
    if fact.get('site'):
        # merge_views has already linked the outer observation to the
        # engine, boot and global rank. Check any inner claims as well.
        if 'rank' in fact:
            require(natural(fact['rank']) and rank == fact['rank'], 'SITE_RANK')
        if 'tp' in fact:
            require(fact['tp'] == tp and all(map(natural,fact['tp'])), 'SITE_TP')
        if 'rank' in fact.get('ownership',{}):
            owner = fact['ownership']['rank']
            require(natural(owner) and owner == rank, 'SITE_OWNER')
        target = dict(site=fact['site'], discovery={str(rank):fact})
        paths = [x['name'] for x in bound_locations(target,rank)]
        stage = ('candidate' if reason=='DP2_READ_ONLY' and fact.get('candidate_only') is True
                 else 'local' if reason=='ValueError SERVICE_READ_ONLY' else 'unresolved')
        return dict(stage=stage,
                    reason=reason, paths=paths, site=fact['site'], method=fact.get('method'),
                    version=fact.get('dispatch',{}).get('variant'))
    return dict(stage='unresolved', reason=reason, paths=[])


def summarize(view, catalogue, installed, *, public=None, row=None):
    """Accept one API startup snapshot, including its archived one-item form."""
    from fault_injection.b3.service_catalogue import TP_NAME

    views = view if type(view) is list else [view]
    require(len(views) == 1 and views[0]['frontend']['api_count'] == 1, 'SINGLE_API_REQUIRED')
    first, = views
    require(first['phase'] == 'startup', 'STARTUP_REQUIRED')
    front = first['frontend']
    require(sorted(front['engines']) == [0,1] and all(map(natural,front['engines']))
            and natural(front['port']) and 0 < front['port'] < 65536, 'FRONTEND')
    census = merge_views(views)
    members = first['members']
    workers = {}
    inventories = {}
    observed = set()
    software = first['identity'][0]['software']['sha256']
    require(re.fullmatch('[0-9a-f]{64}', software), 'IMPLEMENTATION')
    for x, data in zip(first['identity'], first['sites'], strict=True):
        rank = x['rank']
        r = x['replica']
        workers[rank] = dict(engine=r['engine'], local=r['worker_rank'], rank=rank, boot=x['boot'],
                             tp=r['tp'], dp=r['dp'], ep=r['ep'], capacity=x['capacity'])
        observed.update(data['sites'])
        if 'projection_inventory' in data:
            inventories[rank] = _inventory(x, data['projection_inventory'])
    if inventories:
        require(len({i['selection'] for i in inventories.values()}) == 1,'INVENTORY_SELECTION')

    tp_inventory = census.get('tp_inventory')
    variants = {}
    for name, metadata in sorted(catalogue.items()):
        if public and name != public or row is not None and row not in metadata['source_rows']:
            continue
        internal = metadata['internal_name']
        checks = {}
        for data in first['sites']:
            rank = data['rank']
            fact = data['sites'].get(internal)
            if fact is None:
                checks[rank] = dict(stage='missing', reason='NOT_CAPTURED', paths=[])
            else:
                checks[rank] = _site(rank, fact, data.get('projection_inventory'), workers[rank]['tp'])
        stages = {c['stage'] for c in checks.values()}
        paths = [tuple(sorted(c['paths'])) for c in checks.values()]
        matched = len(set(paths)) == 1 and bool(paths[0]) and stages <= {'candidate','local'}
        if stages == {'inventory'}:
            stage = 'inventory'
        elif stages == {'missing'}:
            stage = 'missing'
        elif matched and stages <= {'candidate','local'}:
            stage = 'local'
        else:
            stage = 'unresolved'
        if internal == TP_NAME and tp_inventory and not tp_inventory['candidate_only']:
            stage = 'unresolved'
            matched = False
        variants[name] = dict(internal=internal, source_rows=metadata['source_rows'], stage=stage,
                              positions=list(paths[0]) if matched else [], workers=checks)
    require(variants,'NO_CATALOGUE_MATCH')
    unmapped = sorted(observed - {r['internal_name'] for r in catalogue.values()})
    sample = first['identity'][0]
    dimensions = ('runner','model_role','pp','pcp','dcp','dp','ep_enabled','tp_size','external_kv',
                  'lora','speculative','dbo')
    return dict(run=census['run'], operation=census['operation'], port=census['port'],
                hardware=sample['hardware'], runtime={k:sample['runtime'].get(k) for k in dimensions},
                tp_inventory=tp_inventory,
                profile=census['profile'], api_count=census['api_count'], lb=census['lb'],
                engines=front['engines'], tp=census['tp'], ep=census['ep'], workers=workers,
                prefix=census['prefix'], async_scheduling=census['async_scheduling'],
                development_only=census['development_only'], versions=first['identity'][0]['versions'],
                captured_implementation=software, installed_implementation=installed,
                same_implementation=installed==software, variants=variants, inventory=inventories,
                unmapped=unmapped, control_enabled=False, qualification_granted=False,
                calls_observed=False, state_unchanged=True, exit_code=0)


def lines(result, detail):
    yield (f"只读普查 · {result['profile']} · 端口 {result['port']} · 单 API · "
           f"2 个引擎 · {len(result['workers'])} 个 Worker")
    yield f"TP 组 {result['tp'][0]} / {result['tp'][1]}，EP 组 {result['ep']}"
    if result['development_only']:
        yield '此拓扑只用于开发，TP1 未覆盖多成员归约。'
    if not result['same_implementation']:
        yield '回执与本机安装实现不同。以下保留采集时的事实，版本匹配待核。'
    if result.get('same_manifest') is False:
        yield '投影清单摘要与当前安装包不符，请按采集版本核对位置。'
    if result.get('tp_inventory') and result['tp_inventory'].get('reason'):
        yield 'TP 通信候选未证实，'+result['tp_inventory']['reason']
    yield '本次只读。实际调用、消费和恢复尚需验证，未取得写入资格。'
    for name, item in result['variants'].items():
        stage = item['stage']
        if stage == 'inventory':
            observed = result['inventory']
            counts = sorted({(i['referenced'],i['declared']) for i in observed.values()})
            label = '投影清单已核对，实际可写位置待核'
            if detail:
                label += '。各秩对象引用数与声明数 ' + ', '.join(f'{a}/{b}' for a,b in counts)
        elif stage == 'local':
            label = f"各秩共同记录 {len(item['positions'])} 个位置，需核分派与读者"
        elif stage == 'missing':
            label = '本次未采集，需核对普查范围'
        else:
            label = '位置未确认，需核对逐秩原因'
        yield name+' · '+label
        if detail:
            for pos in item['positions']:
                yield '  '+pos
            reasons = {}
            for rank, site in item['workers'].items():
                reasons.setdefault(site['reason'],[]).append(rank)
            for reason, ranks in reasons.items():
                yield f'  rank {ranks}  {reason}'
            if stage == 'inventory':
                yield '  每个角色的候选路径、融合切片和未绑定原因见 JSON 的 inventory。'


def inspect(path, catalogue, public, row):
    from .service_install import installed_files

    source = Path(path)
    require(source.is_file(),'DISCOVERY_FILE')
    raw = source.read_bytes()
    result = summarize(json.loads(raw,object_pairs_hook=_unique),catalogue,
                       installed_files()['sha256'],public=public,row=row)
    if result['inventory']:
        from fault_injection.b3.service_projection_plan import installed
        manifest, _ = installed()
        result['same_manifest'] = all(i['manifest'] == manifest for i in result['inventory'].values())
    result['receipt_sha256'] = sha256(raw).hexdigest()
    result['ledger_view'] = list(lines(result, bool(public)))
    return result
