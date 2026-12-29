"""Read installed DP2 discovery files locally. No service connection or grant."""
from hashlib import sha256
import json
from pathlib import Path
import re

from .b3_display import bound_locations
from .service_replicas import merge_views, natural, require
from .service_replicas import inventory_receipt as _inventory


def _unique(pairs):
    record = {}
    for key, value in pairs:
        require(key not in record, 'DUPLICATE_FIELD')
        record[key] = value
    return record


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


def _recovery_options(census, variants):
    """Return pre-write constraints only. Startup has no drained owner or permission."""
    from fault_injection.b3.service_persistent_spec import RESTART_POLICY
    from fault_injection.b3.service_projection_plan import contract_rows
    from fault_injection.b3.service_snapshot_budget import BUDGET, OBJECT

    declarations = {r['name']:r for r in contract_rows() if r['mode'] in BUDGET}
    inventory = census.get('query_inventory') or {}
    storage = inventory.get('storage') or {}
    result = {}
    for public, variant in variants.items():
        contract = declarations.get(variant['internal'])
        if contract is None:
            continue
        mode = contract['mode']
        snapshot = dict(strategy=contract['recovery'], rank_limit=BUDGET[mode],
                        object_limit=OBJECT[mode], headroom_verified=False,
                        static_scope='UNVERIFIED', all_workers_bytes=None)
        if storage.get('complete') and not inventory.get('reason'):
            exceeds = any(not w['modes'][mode]['within_scope'] for w in storage['workers'])
            snapshot.update(static_scope='QUERY_AND_INDEX_ONLY',
                            static_status='LIMIT_EXCEEDED' if exceeds else 'WITHIN_STATIC_LIMITS',
                            all_workers_bytes=storage['all_workers_bytes'][mode])
        # Use the profile only to explain the reference policy. A matching profile,
        # an inventory or a size estimate cannot establish a live stack identity.
        if census['profile']=='q4':
            full = dict(reference='q4', strategy=RESTART_POLICY,
                        requires_restart_authorization=True, dedicated_only=True,
                        release_after_clean=False, counts_as_online_clean=False,
                        proof=['new_engine_and_worker_boots','original_load_source',
                               'fresh_caches','successful_new_request'])
        elif census['profile']=='v41':
            full = dict(reference='v41', strategy='NATIVE_RELOAD_PENDING',
                        requires_no_write_control=True, service_interruption=True,
                        proof=['actual_loader_and_artifact','all_participants',
                               'weights_and_derived_layout','cache_invalidation',
                               'rebind','successful_new_request'])
        else:
            full = dict(reference=None, strategy='UNVERIFIED')
        result[public] = dict(mode=mode, semantic_version=contract['version'],
                              snapshot=snapshot, full_scope=full, selected_strategy=None,
                              automatic_fallback=False, release_authorized=False,
                              recovery_proven=False, control_enabled=False)
    return result


def _persistent_summary(profile, members, inventories):
    from fault_injection.b3.service_projection_plan import installed as manifest
    from fault_injection.b3.service_persistent_plan import coverage
    try:
        if not inventories:
            raise ValueError('NO_PROJECTION_INVENTORY')
        digest, doc = manifest()
        return coverage(profile, members, inventories, digest, doc)
    except (ValueError, RuntimeError, ImportError, KeyError, TypeError, OSError) as exc:
        # A historical dump may belong to a different installed manifest. Keep
        # its local observations without applying the current logical denominator.
        return dict(reason=str(exc)[:144], references_complete=False, control_enabled=False,
                    qualification_granted=False)


def _persistent_lines(report, detail):
    if not report:
        return
    if 'reason' in report:
        yield '持久改写的全范围待核，'+report['reason']
        return
    counts = '，'.join(f'{key} {v:,}' for key,v in report['by_encoding'].items())
    yield (f"主干量化权重共 {report['logical_weights']:,} 个逻辑键（{counts}）。"
           '物理写入、真实消费和恢复需分别验证。')
    if report['mtp_separate']:
        yield f"另列草稿权重 {report['mtp_separate']:,} 个逻辑键，不计入主干。"
    if 'W4A8_DYNAMIC' in report['by_encoding']:
        yield 'W4 需独立的有符号码位与增益规则，不能沿用 W8 偏移。'
    for worker in report['workers']:
        if detail or worker['missing']:
            yield (f"  秩 {worker['rank']} 绑定 {worker['modules']} 个模块，"
                   f"其中 {worker['joint_projections']} 个合并主投影与索引，"
                   f"缺 {len(worker['missing'])} 个角色位置。")
        if detail:
            for gap in worker['missing']:
                yield f"    第 {gap['layer']} 层 {gap['role']} · {gap['reason']}"


def _routed_limits(options):
    for mode, scope in options.items():
        title='权重码' if mode=='weight' else '尺度及派生副本'
        if not scope['complete']:
            yield f"路由专家{title}的全组快照范围待核，{scope['reason']}。"
            continue
        yield (f"路由专家{title} · {scope['encoding']} · {scope['logical_projections']:,} 个逻辑投影，"
               f"全组独立存储共 {scope['all_workers_bytes']:,} 字节。")
        if mode=='weight' and scope['encoding']=='W4A8_DYNAMIC':
            yield (f"独立候选 {scope['name']}，按有符号码加 {scope['gain']} 并饱和。"
                   "不计入 W8 或错误重量化的覆盖。")
        buckets={}
        for r in scope['workers']:
            key=tuple(r[k] for k in ('resident_bytes','objects','largest','oversized'))
            buckets.setdefault(key,[]).append(r['rank'])
        for (size,n,largest,excess),ranks in buckets.items():
            who='每秩' if len(ranks)==len(scope['workers']) else f'秩 {ranks}'
            yield (f"  {who} {n} 个对象共 {size:,} 字节，最大对象 {largest:,} 字节，"
                   f"其中 {excess} 个超过单对象上限。")
        if scope['static_status']=='LIMIT_EXCEEDED':
            yield '该专家范围超出快照上限。保留所选范围，写入前需核实独立恢复方式。'
        else:
            yield '未超过静态字节限额。仍须核实编码、全组可用空间和实际恢复能力。'


def _recovery_lines(options):
    if not options:
        return
    yield '持久改写须在注入前按目标栈和范围选定恢复方式。只读报告不选择策略，失败时保持隔离。'
    for public, option in options.items():
        snap = option['snapshot']
        yield (f"{public} · 快照每秩上限 {snap['rank_limit']:,} 字节，"
               f"单对象上限 {snap['object_limit']:,} 字节。写前须核对所有分片与全组可用容量。")
    policies = {option['full_scope']['strategy'] for option in options.values()}
    if 'RESTART_REQUIRED' in policies:
        yield ('Qwen4 当前参考栈全范围需重启（RESTART_REQUIRED）。仅限获准重启的专用实例。'
               'clean 后仍须隔离，待重启后核对新实例全员身份、原始加载来源、缓存和新请求。'
               '重启恢复单列，不计在线 clean。')
    if 'NATIVE_RELOAD_PENDING' in policies:
        yield ('V4.1 全范围原生重载待现场验证。重载期间服务会暂停，大模型可能耗时较长。'
               '须先做无注入对照，核对真实加载器、制品、全组完成、派生布局、缓存失效、重新绑定和新请求。')


def summarize(view, catalogue, installed, *, public=None, row=None):
    """Accept one API startup snapshot, including its archived one-item form."""
    from fault_injection.b3.service_catalogue import TP_NAME, CONTRACTS, variant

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
        if not public and metadata.get('alias_of'):
            continue
        internal = metadata['internal_name']
        if 'sampling' in metadata:
            from .b3_public_names import sampling_public
            actual=sampling_public(census['profile']) if installed==software else None
            if not actual or (name!=actual and not metadata.get('alias_of')):
                reason='SERVICE_SAMPLER_MISMATCH' if actual else 'SERVICE_SAMPLER_UNRESOLVED'
                variants[name]=dict(internal=internal,source_rows=metadata['source_rows'],
                                    stage='unresolved',positions=[],applicable_command=actual,
                                    workers={k:dict(stage='unresolved',reason=reason,paths=[]) for k in workers})
                continue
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
        # This is a declaration in the matching package, not a runtime hit.
        if installed == software and internal in CONTRACTS:
            variants[name]['declared_variant'] = variant(internal,census['profile'])
            if metadata.get('alias_of'):
                variants[name]['applicable_command']=actual
    require(variants,'NO_CATALOGUE_MATCH')
    unmapped = sorted(observed - {r['internal_name'] for r in catalogue.values()})
    from fault_injection.b3.service_expert_storage import routed_snapshot_limit
    recovery = _recovery_options(census,variants)
    modes = sorted({item['mode'] for item in recovery.values()})
    routed = {k:routed_snapshot_limit(census, first['sites'], k) for k in modes}
    persistent = _persistent_summary(census['profile'],members,inventories) if recovery else None
    sample = first['identity'][0]
    dimensions = ('runner','model_role','pp','pcp','dcp','dp','ep_enabled','tp_size','external_kv',
                  'lora','speculative','dbo')
    return dict(run=census['run'], operation=census['operation'], port=census['port'],
                hardware=sample['hardware'], runtime={k:sample['runtime'].get(k) for k in dimensions},
                tp_inventory=tp_inventory, query_inventory=census.get('query_inventory'),
                expert_inventory=census.get('expert_inventory'),
                profile=census['profile'], api_count=census['api_count'], lb=census['lb'],
                engines=front['engines'], tp=census['tp'], ep=census['ep'], workers=workers,
                prefix=census['prefix'], async_scheduling=census['async_scheduling'],
                development_only=census['development_only'], versions=first['identity'][0]['versions'],
                captured_implementation=software, installed_implementation=installed,
                same_implementation=installed==software, variants=variants, inventory=inventories,
                recovery_options=recovery,persistent_scope=persistent,routed_limits=routed,
                unmapped=unmapped, control_enabled=False, qualification_granted=False,
                calls_observed=False, state_unchanged=True, exit_code=0)


def _query_lines(report, detail):
    if report.get('reason'):
        yield 'V4.1 查询投影的全组绑定待核，'+report['reason']
        return
    layers = report['bound_layers']
    yield (f"V4.1 查询投影按 TP 组核到 {len(layers)} 层，"
           f"索引源 {report['index_sources']}，每份索引有 {report['replicated_index_heads']} 个头。")
    yield '当前清单对应公开候选元数据，现场权重、分派及读者需独立核实。'
    if report['unresolved']:
        yield '未核齐的层为 '+', '.join(report['unresolved'])+'。请先核对各引擎的来源层与分片。'
        if detail:
            for layer, failed in report['unresolved'].items():
                for item in failed:
                    where = f"秩 {item['rank']}" if 'rank' in item else f"上游层 {item['upstream']}"
                    yield f"  第 {layer} 层 · {where} · {item['reason']}"
    storage = report['storage']
    if not storage['complete']:
        yield '快照范围未核齐，请补对应 Worker 的物理布局回执。'
        if detail and 'reason' in storage:
            yield '  '+storage['reason']
        return
    for key, label in (('weight','权重'), ('weight_scale','尺度与派生副本')):
        groups = {}
        for worker in storage['workers']:
            entry = worker['modes'][key]
            reasons = tuple(sorted({x['reason'] for x in entry['gaps']}))
            groups.setdefault((entry['resident_bytes'],entry['rank_limit'],reasons),[]).append(worker['rank'])
        for (size, limit, gaps), ranks in groups.items():
            who = '每秩' if len(ranks)==len(storage['workers']) else f'秩 {ranks}'
            status = '超出单秩上限' if 'SET_LIMIT' in gaps else ('需核存储限制' if gaps else '未超出静态上限')
            yield f"{label}快照 · {who} {size:,} 字节，上限 {limit:,} 字节，{status}。"
            if gaps and detail:
                yield '  '+', '.join(gaps)
    if storage.get('all_workers_bytes'):
        total = storage['all_workers_bytes']
        yield (f"全组分别备份时，权重共 {total['weight']:,} 字节，"
               f"尺度与派生副本共 {total['weight_scale']:,} 字节。")
    yield '以上按声明的主查询和索引投影计算，写前还需核齐全部设备与主机余量。'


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
    experts = result.get('expert_inventory')
    if experts:
        if experts.get('reason'):
            yield '专家分片待核，'+experts['reason']
        else:
            yield (f"{experts['encoding']} 专家槽 · {len(experts['checked'])}/{experts['declared']} 层"
                   '符合静态连续分片。每步实际派发、读者和恢复待验。')
            fields = experts.get('operands')
            if fields:
                yield (f"已核专家物理字段 {len(fields['layers'])}/{experts['declared']} 层，"
                       f"对应 {fields['logical_projections']} 个逻辑投影。共享视图不重复计写区。")
                if detail:
                    for item in fields['by_owner']:
                        yield (f"  秩 {item['rank']} · 权重 {item['weight_objects']} 区"
                               f"共 {item['weight_bytes']} 字节，尺度及副本 {item['scale_objects']} 区"
                               f"共 {item['scale_bytes']} 字节，别名视图 {item['views']} 个")
                    for layer, gaps in fields['unresolved'].items():
                        for gap in gaps:
                            who = f"秩 {gap['rank']} " if 'rank' in gap else ''
                            yield f"  第 {layer} 层 · {who}{gap['reason']}"
            if detail:
                for layer, gaps in experts['unresolved'].items():
                    for gap in gaps:
                        who = f"秩 {gap['rank']} " if 'rank' in gap else ''
                        yield f"  第 {layer} 层 · {who}{gap['reason']}"
    if result.get('query_inventory'):
        yield from _query_lines(result['query_inventory'], detail)
    yield from _persistent_lines(result.get('persistent_scope'), detail)
    yield from _routed_limits(result.get('routed_limits',{}))
    yield from _recovery_lines(result.get('recovery_options'))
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
        declared=item.get('declared_variant')
        if declared:
            label+=f" · {declared['primitive_id']}@{declared['semantic_version']}"
        if item.get('applicable_command'):
            label+='。当前采样路径请显式选择 '+item['applicable_command']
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
