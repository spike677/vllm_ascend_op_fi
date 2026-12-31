"""Assemble a reproducible, non-published review archive from sealed blue inputs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import zipfile

from .paired_kit_check import (DEFAULT_PROFILE, check_combination, check_row, default_environment,
                               digest, equal, exported_profile, loads, need)


SEAL = '4f95d76de4d378635e6b9e3010eca428b2e2e5fb6bd8b64f409aff1211cc0dc4'
VOCAB = '18b7e9249520627d06f1378de30195c11b695af477d7775bd799437f6761141c'


def requirement(row):
    if row['row'] != 35:
        return row['fault']
    # Validate the archived column separately. Its historic label belongs to row 28.
    title = row['calculation']['requirement']
    need(title == '注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序', 'KIT_ROW35')
    return title


def read(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, 'PIN_' + path.name)
    return raw


def compact(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()


def historical_binding(item, row, model):
    """Reconcile the original, limited blue bindings. Do not infer approval on any new boot."""
    q = item['projection']
    chosen = q['selected_layers']
    expert = q['families'] == ['experts']
    suffix = ['mlp.experts.routed_experts'] if expert else [
        'self_attn.qkv_proj', 'self_attn.indexer.index_qk_proj']
    targets = {'language_model.model.layers.%d.%s' % (layer, name) for layer in chosen for name in suffix}
    details = []
    for paths, bound in zip(row['targets'], row['declared_binding'], strict=True):
        routes = bound['reader_routes']
        dispatch = bound['dispatch']
        need(dispatch['manifest'] == model['sha256'] and len(paths) == len(targets)
             and set(paths) == targets, 'ACTUAL_TARGETS')
        if expert:
            need(row['reader_contract'] == 'grouped_matmul_swiglu_quant_v2,npu_grouped_matmul'
                 and routes['w2'] == 'npu_grouped_matmul' and
                 routes['w13'] == ['grouped_matmul_swiglu_quant_v2'] * len(chosen)
                 and dispatch['fused'] == [True] * len(chosen), 'ACTUAL_GROUPED_READERS')
        else:
            need(row['reader_contract'] == 'npu_quant_matmul' and
                 sorted(r['layer'] for r in routes) == chosen and
                 all(r['branch'] == 'direct_apply' and r['hot'] is False and
                     [r['qkv'],r['index']] == ['language_model.model.layers.%d.%s' %
                      (r['layer'], name) for name in suffix] for r in routes), 'ACTUAL_QSA_READERS')
        details.append(dict(paths=len(paths), selection=dispatch['selection'],
                            reader_routes=routes, dispatch_sha256=bound['dispatch_sha256']))
    return details


def history(item, prior, vocab, model):
    """Never derive a live permission from a command, prior grant or equivalent code."""
    for ref in item['receipts']:
        source = ref['source']
        record = dict(source=source, topology=ref.get('topology'), archive=ref['archive'], wheel=ref['wheel'],
                      permission_sha256=None, bound_targets=None, observed=ref.get('blue_observation'))
        if source in prior['runs']:
            run = prior['runs'][source]
            chosen, = [r for r in run['combinations'] if r['public'] == item['public']]
            need(run['archive'] == ref['archive'] and run['wheel'] == ref['wheel'] and
                 chosen['internal'] == item['internal'] and chosen['target_filter'] == item['scope'] and
                 chosen['reader_contract'] == ref['observed']['readers_declared'], 'HISTORY_READER')
            need(len(chosen['targets']) == len(run['members']) and
                 {c['program'] for c in chosen['cycles']} == {'dcat', 'dcatpfi-registry'} and
                 all(c['audit'] is True for c in chosen['cycles']), 'HISTORY_RECOVERY')
            if 'projection' in item:
                record['binding_by_rank'] = historical_binding(item, chosen, model)
            tp = run['tp']
            need(tp and all(len(group) == len(tp[0]) for group in tp), 'HISTORY_GROUP')
            topology = f'DP{len(tp)}_TP{len(tp[0])}'
            if all(run['ep']):
                topology += f"_EP{len(run['ep'][0])}"
            need(record['topology'] in (None, topology), 'HISTORY_TOPOLOGY')
            record.update(topology=topology, api_count=run['api_count'], original_task=run['task'], reader=chosen['reader_contract'],
                          permission_sha256=run['permit_sha256'], bound_targets=chosen['targets'],
                          ranks=run['members'], original_operation=chosen['observed'],
                          endpoints=ref['observed']['endpoints'])
        elif source == 'vocab-history-dev175.json':
            original, = [v for v in vocab['windows'].values() if v['public'] == item['public']]
            need(original['archive'] == ref['archive'] and original['installed_wheel'] == ref['wheel']
                 and original['row'] == item['parent']['row'], 'VOCAB_HISTORY')
            record.update(reader=original['reader'], endpoints=original['modes'])
        else:
            # Some earlier blue reviews have no paired grant transcript.
            need('observed' not in ref and record['observed'] is not None, 'HISTORY_UNKNOWN')
        yield record


def coverage(row, defaults, model):
    spec = defaults[row['internal']]
    families = spec['candidate_families']
    part = row['projection']
    need(part['actual_84'] is part['live_authority'] is part['installation'] is None and
         set(part['families']) <= set(families), 'PROJECTION_PERMISSION')
    total = sum(model['roles'][k]['weights'] for k in families)
    need(part['family_keys'] == sum(model['roles'][k]['weights'] for k in part['families']) and
         part['selected_keys'] + part['excluded_keys'] == part['family_keys'] and
         part['boundary_keys'] + part['opaque_down_projection_keys'] == part['selected_keys'],
         'PROJECTION_ACCOUNTING')
    return dict(default_families=families, default_keys=total, other_family_keys=total-part['family_keys'],
                local_rule=spec['local_rule'], unit=model['unit'], default=spec['default'], **part)


def environment(task, rows):
    check_combination(task, rows)
    if task == DEFAULT_PROFILE:
        return default_environment()
    out = dict(DCAT_SERVICE_PROFILE='q4', DCAT_DEDICATED_DP='isolated-q4-2x2', DCAT_DEDICATED_TASK=task)
    if task == 'q4-dp-queries':
        out['DCAT_QSA_AXIS'] = 'acceptance'
    if task.startswith('q4-ep-'):
        out['DCAT_EP_DETAIL'] = 'acceptance'
    layers = {r['target_filter']['layers'] for r in rows if 'layers' in r['target_filter']}
    if layers:
        out['DCAT_DP_WEIGHT_LAYERS'], = layers
    policy, = {r['recovery'] for r in rows}
    if policy == 'RESTART_REQUIRED':
        out['DCAT_DEDICATED_RECOVERY'] = policy
    return out


def default_profile(root):
    """Read the current installation's default export, independently of sealed dev179.

    The caller supplies an existing exports/q4-default directory. The absent
    selector is part of the profile. No historical result or grant is imported.
    """
    from dcatpfi_tools.service_install import installed_files
    from fault_injection.b3.service_catalogue import CONTRACTS
    rows, summary = exported_profile(Path(root), DEFAULT_PROFILE, default_environment(), installed_files())
    records = []
    for row in rows:
        spec = CONTRACTS[row['internal']]
        records.append(dict(row, semantic=dict(row=row['rows'][0], consumer_role=spec.role.consumer),
                            projection=None, blue=[], basis='no_attached_receipt',
                            field_authority=None, actual_84=None))
    return dict(check=summary, environment=environment(DEFAULT_PROFILE, rows), records=records)


def join(row, bound, item, scope, prior, vocab, wheel):
    check_row(row['task'], row, dict(bound, actual_84=None, field_authority=None))
    contract = bound['contract']
    if 'dedicated' in contract:
        need(row['operation']['encoding_bits'] == 4 and row['recovery'] == 'RESTART_REQUIRED'
             and item['parent']['descriptor'] is None and contract['dedicated']
             and contract['calculation'] == item['sources']['calculation'], 'DEDICATED_CODE')
    else:
        need(item['parent']['descriptor'] == contract['descriptor'] and
             item['parent']['consumer_role'] == contract['reader_role'], 'BOUND_READER')
    need(all(v is None for v in bound['actual_84'].values()) and item['actual_84'] is None and
         item['identity'] == row['operation'] and item['scope'] == row['target_filter'] and
         item['recovery'] == row['recovery'] and item['internal'] == row['internal'] and
         item['parent']['row'] in row['rows'], 'BOUND_CONTRACT')
    receipts = list(history(item, prior, vocab, scope['model']))
    origin = 'blue_same_wheel' if any(r['wheel'] == wheel for r in receipts) else (
        'prior_only' if receipts else 'no_device_receipt')
    need((not receipts) == (row['recovery'] == 'RESTART_REQUIRED'), 'MISSING_HOLD')
    return dict(row, semantic=item['parent'], candidate_functions=item['sources'],
                projection=coverage(item, scope['defaults'], scope['model']) if 'projection' in item else None,
                blue=receipts, basis=origin, field_authority=None, actual_84=None)


def table(tasks):
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerow(('任务', '主库行', '公开名', '原语', '语义版本', '读者角色', '显式范围', '恢复约定',
                     '蓝区来源', '已知许可来源', '默认候选键', '本任务选择键', '适配边界键', '另族键',
                     '本族排除键', '不可见W2键', '现场许可', '现场实测'))
    for task, config in tasks.items():
        for r in config['records']:
            q = r['projection'] or {}
            writer.writerow((task, r['semantic']['row'], r['public'], r['operation']['primitive_id'],
                             r['operation']['semantic_version'], r['semantic']['consumer_role'],
                             json.dumps(r['target_filter'], sort_keys=True), r['recovery'], r['basis'],
                             ','.join(x['source'] for x in r['blue'] if x['permission_sha256']) or '未关联',
                             *(q.get(k, '') for k in ('default_keys', 'selected_keys', 'boundary_keys',
                                                       'other_family_keys','excluded_keys','opaque_down_projection_keys')),
                             '无', '未验'))
    return stream.getvalue().encode('utf-8-sig')


def assemble(service, artifacts):
    seal = loads(read(service/'paired-evidence-dev179b.json', SEAL))

    def source(key):
        return loads(read(service/key, seal['evidence'][key]))

    client = source('paired-client-dev179c.json')
    impact = source('paired-impact-dev179a.json')
    binding = source('paired-binding-dev179.json')
    prior = source('paired-prior-dev179a.json')
    vocab = loads(read(service/'vocab-history-dev175.json', VOCAB))
    tasks = {}
    profiles = client['windows']['profiles']
    first = client['checks']['q2']['native']
    reference = {k: first[k] for k in ('config', 'argv')}
    need(all(equal(client['checks']['q3']['native'][k], v) for k, v in reference.items()), 'REFERENCE')
    wheel = seal['wheel']
    name = source('build-dev179.json')['wheel']
    need(re.fullmatch(r'demoncatpfi-[a-zA-Z0-9.\-]+\.whl', name) and wheel == impact['wheel'], 'NAME')
    files = {
        name: read(artifacts/'artifact-dev179'/name, wheel),
        'q4-validation.pyz': read(artifacts/'paired-client-dev179c/q4-validation.pyz', seal['client']),
        'preflight.py': Path(__file__).with_name('paired_kit_check.py').read_bytes(),
        'README.md': (service/'paired-kit-dev179.md').read_bytes(),
        'reference-argv.json': compact(reference['argv']),
    }
    for task, summary in sorted(profiles.items()):
        path = artifacts/'paired-exports-dev179'/task
        for label, key in [('commands.json','commands_sha256'), ('paired.cfe','cfe_sha256')]:
            files['exports/' + task + '/' + label] = read(path/label, summary[key])
        rows = loads(files['exports/' + task + '/commands.json'])['commands']
        config, = [e for e in binding['exports'] if e['commands'][0]['task'] == task]
        records = []
        for row in rows:
            item, = [r for r in impact['commands'] if r['task'] == task and r['public'] == row['public']]
            bound, = [r for r in config['commands'] if r['public'] == row['public']]
            records.append(join(row, bound, item, impact['projection_scope'], prior, vocab, wheel))
        tasks[task] = dict(check=summary, environment=environment(task, rows), records=records)

    rows = [r for t in tasks.values() for r in t['records']]
    totals = seal['summary']
    need(len(tasks) == totals['tasks'] and len(rows) == len(impact['commands']) == totals['combinations']
         and len({r['public'] for r in rows}) == totals['public']
         and len({r['semantic']['row'] for r in rows}) == totals['rows']
         and Counter(r['recovery'] for r in rows) == totals['by_recovery']
         and Counter(r['basis'] for r in rows) == dict(blue_same_wheel=totals['same_install'],
            prior_only=totals['historical_only'], no_device_receipt=totals['missing']), 'TOTALS')
    kit = dict(schema='paired-review.1', scope='offline_review_only', authorization=None,
               field_elf_proven=False, qualification_granted=False, reference=reference,
               wheel=wheel, wheel_name=name, client=seal['client'], implementation=seal['implementation'],
               baseline_sha256=SEAL, vocab_history_sha256=VOCAB, tasks=tasks, summary=totals,
               projection=impact['projection_scope'], descriptors=seal['descriptors'])
    files['index.json'] = compact(kit)
    files['scope.tsv'] = table(tasks)
    files['SHA256SUMS'] = ''.join(sha256(raw).hexdigest() + '  ' + path + '\n'
                                  for path, raw in sorted(files.items())).encode()
    return files


def declared(service, artifacts, *, review_commit, unified=False):
    """Package the dedicated external profile without importing a historical grant or task."""
    from tools.service_validation.paired_q4 import arguments
    from .build_paired_accept import build
    from tempfile import TemporaryDirectory

    build_info = loads((artifacts/'build.json').read_bytes())
    wheel = build_info['wheel']
    summary = loads((artifacts/'field-commands.json').read_bytes())
    client = loads((artifacts/'field-client.json').read_bytes())
    check = summary['check']
    binary = 'paired-accept.pyz'
    need(re.fullmatch('[0-9a-f]{40}',review_commit) and
         client['tool']['sha256']==summary['client'] and summary['wheel']==build_info['sha256']
         and not client['tool']['product_included'] and not check['qualification_granted']
         and check['task']=='model.1' and check['entry']=='DEDICATED','KIT_PROFILE')
    with TemporaryDirectory() as td:
        need(build(Path(__file__).resolve().parents[1]/'service_validation',Path(td)/binary)
             ==client['tool'],'CLIENT_SOURCE')
    files = {wheel:read(artifacts/wheel,build_info['sha256']),
             binary:read(artifacts/binary,summary['client']),
             'q4.model.json':read(artifacts/'q4.model.json',check['model_release']['digest']),
             'field/commands.json':read(artifacts/'declared-field/commands.json',check['commands_sha256']),
             'field/paired.cfe':read(artifacts/'declared-field/paired.cfe',check['cfe_sha256']),
             'prepare.py':Path(__file__).with_name('paired_prepare.py').read_bytes(),
             'README.md':(service/'declared-kit.md').read_bytes()}
    selected=loads(files['field/commands.json'])
    records=selected['commands']
    need(check['model_release']==selected['model_release'] and selected['implementation']==check['implementation']
         and selected['profile']=='isolated-q4-2x2' and selected['task']=='model.1'
         and selected['version']==check['version'] and not selected['control_enabled']
         and not selected['field_elf_proven'] and not selected['qualification_granted']
         and check['model_release']['source']=='external' and check['actions']==3*len(records)
         and sorted(r['public'] for r in records)==check['public'],'KIT_COMMANDS')
    if unified:
        return _current(service,artifacts,review_commit,build_info,check,summary,records,files)
    # The legacy four-command format has no secondary source or repeated row.
    need(len(records)==4 and all(len(r['rows'])==1 for r in records)
         and len({r['rows'][0] for r in records})==4,'KIT_SCOPE')
    names={r['rows'][0]:r['public'] for r in records}
    need(len(names)==len(records) and set(names)=={9,11,18,20}
         and all(r['task']==('q4-dp-text' if r['rows']==[18] else 'q4-combined') and
                 r['recovery']=='ONLINE_CHECK_REQUIRED' for r in records),'KIT_SCOPE')
    tests={}
    for group in ('scope-regression','role-regression','field-regression'):
        fact=loads((artifacts/(group+'.json')).read_bytes())
        need(fact['ok'] and not fact['skipped'] and fact['wheel']==check['implementation'],'KIT_TEST')
        tests[group]=dict(count=fact['tests'],receipt=digest(artifacts/(group+'.json')))
    # Historical references are descriptive only. Never determine executable coverage from them.
    source=service.parent/'active41-q4.json'
    archive=service/'paired-binding-dev179.json'
    old=loads(archive.read_bytes())
    history={n for item in old['exports'] for entry in item['commands'] for n in entry['rows']}
    reasons={1:'配置项',4:'配置项',5:'配置项',8:'部署无 PCP 恢复触发',25:'范围外',27:'引用第 15 行',
             29:'目标硬件不适用',33:'分区实现与发射证据不足',34:'融合加数及转换边界未证',
             35:'等价输入与实际归约次序未证',36:'配置项'}
    hints={2:'联合持久项只读。全范围需整服重启，未授权写入',21:'联合持久项只读。尺度及派生量恢复待证',
           7:'MLP 输出与全域专家超额分开，实际派发待证',13:'逻辑选路和物理副本变化分开',
           23:'非有限传播代理无法证明内部首错',24:'Qwen4 重复计数与指数噪声分别验收',
           26:'残差读者证据不代表内核错址',28:'核含 sink 重标与分母重放',
           38:'核两个 TP 数据 SUM，Native 另验',39:'内部累加越界阶段待证',40:'完整 KV 和单 K 证据分别核实',
           41:'尾列要求有效写后、读取前及新值恢复'}
    live={9:'QSA 和路由专家饱和。融合 W2 未暴露源单列',11:'激活再量化。融合 W2 未暴露源单列',
          18:'主 Q 归一化至旋转读者，按层核对',20:'同请求有效前驱、共享读者与归还。视觉未纳入'}
    rows=loads(source.read_bytes())['rows']
    need([x['row'] for x in rows]==list(range(1,42)) and set(reasons)==set(range(1,42))-history,
         'KIT_LEDGER')
    table=io.StringIO()
    out=csv.writer(table)
    out.writerow(['库行','历史需求','dev179 任务目录','本清单公开操作','本次范围或缺口','黄区实测','资格'])
    for row in rows:
        n=row['row']
        why=live.get(n) or reasons.get(n) or '未纳入外置执行范围。'+hints.get(n,'旧任务证据不可代签')
        out.writerow([n,requirement(row),'有' if n in history else '无',names.get(n,'未开放'),
                      why,'待实测' if n in names else '无','未授予'])
    files['scope-41.csv']=table.getvalue().encode('utf-8-sig')
    argv=['vllm',*arguments('@MODEL@',19789)]
    argv[argv.index('--port')+1]='@PORT@'
    kit=dict(schema='declared-review.1',product=build_info['commit'],tools=review_commit,
             version=check['version'],wheel=wheel,wheel_sha256=summary['wheel'],
             installed=check['implementation'],model_sha256=check['model_release']['digest'],
             client_sha256=summary['client'],argv=argv,order=[names[i] for i in (9,18,20,11)],
             roles=selected['task'],tests=tests,authority=None,blue_device=None,field_device=None,
             qualification_granted=False,field_elf_proven=False,
             history={f.name:digest(f) for f in (source,archive)},
             files={k:sha256(v).hexdigest() for k,v in files.items()})
    files['kit.json']=compact(kit)
    files['SHA256SUMS']=''.join(sha256(data).hexdigest()+'  '+path+'\n'
                                for path,data in sorted(files.items())).encode()
    return files


PREDECESSOR='b3.row31.previous_token_scale'


def declared_delta(history, rows):
    """Offline differences from the reviewed 14-task inventory. Never a grant.

    The history fixes semantic versions and the expected set independently of
    the new export. A joined role still needs runtime bindings and readers.
    """
    need(history['schema']=='paired-source-join.1' and not history['qualification_granted']
         and history['commit']=='73f4080053394739f64215310ec0858e33b9f7d1',
         'DELTA_ARCHIVE')
    previous=[c for group in history['exports'] for c in group['commands']]
    expected={}
    held=[]
    for old in previous:
        key=old['internal']
        if old['rows'] in ([2],[21]):
            held.append(dict(internal=key,task=old['task'],reason='JOINT_DISCOVERY_ONLY'))
            continue
        # Legacy provenance includes overlapping effects. The visual precision
        # operation has one primary row. It never counts as two other actions.
        primary=old['rows'][0]
        need(old['rows']==[primary] or (old['rows']==[16,20,32] and
             old['public']=='vision.compute_precision'),'DELTA_ROW')
        name='sampling.repeat_counter' if primary==24 else old['public']
        item=expected.setdefault(key,dict(primary=primary,public=name,operation=old['operation'],
                                           sources=old['rows'],origins=[],alias=(
                                               'pfi_sampling_repeat_counter' if primary==24 else old['alias'])))
        need((name,old['operation'],old['rows'])==(item['public'],item['operation'],item['sources'])
             and (primary==24 or old['alias']==item['alias'])
             and old['recovery']=='ONLINE_CHECK_REQUIRED','DELTA_SEMANTIC')
        item['origins'].append(dict(task=old['task'],selection=old['target_filter']))
    need(Counter((h['task'],h['internal']) for h in held)==Counter([
         ('q4-dp-persistent','b3.row2.weight_requant'),
         ('q4-ep-resident-codes','b3.row2.expert_i4_code_offset'),
         *((t,'b3.row21.weight_scale_corruption') for t in (
             'q4-dp-persistent','q4-dp-scales','q4-ep-resident-scales'))]), 'DELTA_HELD')
    need(len(history['exports'])==14 and len(previous)==44 and len(held)==5
         and len(expected)==32 and len({r['primary'] for r in expected.values()})==28,
         'DELTA_BASE')
    # This edge was not present in the 14-task archive. Pin its reviewed
    # contract independently, without claiming the older two-entry proof.
    # Decode the frozen 14-task layout before reporting the current public rows.
    for item in expected.values():
        item['historical_primary']=item['primary']
        if item['public'] in ('quant.batch_scale_crowding','attention.alias_write_loss'):
            primary=15 if item['public']=='quant.batch_scale_crowding' else 27
            item.update(primary=primary,sources=[primary])
        if item['public']=='vision.spatial_padding':
            item['operation']=dict(item['operation'],semantic_version='3.1.0',gain=1)
        if item['public']=='lm_head.vocabulary_collapse':
            need(item['operation']['semantic_version']=='3.0.0','VOCAB_HISTORY')
            item['operation']=dict(item['operation'],semantic_version='4.0.0')
    need(PREDECESSOR not in expected,'DELTA_EDGE_COLLISION')
    expected[PREDECESSOR]=dict(primary=31,historical_primary=31,public='quant.previous_token_scale',sources=[31],
        operation=dict(primitive_id='activation_scale_predecessor',semantic_version='1.0.0',
                       mode='previous_scale',gain=1),
        origins=[],alias='pfi_quant_previous_t_61a16aae')
    operand='b3.row20.visual_operand_quant'
    expected[operand]=dict(primary=20,historical_primary=None,public='vision.operand_quant',sources=[20],
        operation=dict(primitive_id='operand_quant',semantic_version='1.0.0',mode='operand_quant',gain=4),
        origins=[],alias='pfi_vision_operand_quant')
    need(len(rows)==len(expected) and {r['internal'] for r in rows}==set(expected)
         and len({r['public'] for r in rows})==len(rows)
         and len({r['alias'].casefold() for r in rows})==len(rows),'DELTA_ROSTER')
    if any(r['task']=='model.1' for r in rows):
        from fault_injection.b3.service_catalogue import check_precision_ledger
        check_precision_ledger(rows)
    for rec in rows:
        ref=expected[rec['internal']]
        tasks=sorted(o['task'] for o in ref['origins'])
        if rec['internal']==PREDECESSOR:
            task='q4-combined'
        elif rec['internal']==operand:
            task='visual'
        elif len(tasks)>1:
            need(tasks==['q4-dp-queries','q4-ep-stack'],'DELTA_COMPOSITION')
            task='q4-combined'
        else:
            task=tasks[0]
        public=ref['public']
        need((rec['task'],rec['public'],rec['rows'],compact(rec['operation']))==
             ('model.1' if 'role' in rec else task,public,ref['sources'],compact(ref['operation']))
             and rec['alias']==ref['alias'] and rec['target_filter']=={}
             and rec['recovery']=='ONLINE_CHECK_REQUIRED',
             'DELTA_CONTRACT')
        for field,binary,selector,verbs in (
                ('dcat','dcat',public,('inject','query','clean')),
                ('registry','dcatpfi-registry','m'+public.encode().hex(),('enable','status','disable'))):
            need(rec[field]=={a:[binary,b,selector] for a,b in zip(
                ('enable','status','disable'),verbs,strict=True)},'DELTA_ARGUMENTS')
        ref.update(protocol=task,recovery=rec['recovery'])
    need(len({(r['public'],r['operation']['primitive_id'],r['operation']['semantic_version'],r['task'])
              for r in rows})==34,'DELTA_VARIANT')
    by_row=Counter(e['primary'] for e in expected.values())
    need({k:n for k,n in by_row.items() if n>1}=={7:2,20:3,30:2,31:2},'DELTA_VARIANT_AXIS')
    return dict(schema='model.1.review-delta.1',profiles=len(history['exports']),
                previous=len(previous),primary_rows=sorted({v['primary'] for v in expected.values()}),
                names=len(rows),actions=len(rows)*3,entries=expected,excluded=held,
                device_test=False,permission=False,qualification_granted=False)


def blue_evidence(roster, index, replay_bytes):
    """Check one completed run, never fill a missing entry from another wheel or service."""
    need(roster['schema']=='model.1.review-delta.1' and not roster['permission']
         and not roster['qualification_granted'], 'BLUE_ROSTER')
    need(sha256(replay_bytes).hexdigest()==index['replay_sha256'], 'BLUE_REPLAY_DIGEST')
    report=loads(replay_bytes)
    blue=index['blue']
    need(index['blue_device_proven'] is True and index['guard_stops']==0
         and all(index[k] is False for k in ('persistent_write','qualification_granted','published',
                                             'yellow_elf','field_device'))
         and report['qualification_granted'] is False and report['yellow_elf'] is False,
         'BLUE_BOUNDARY')
    need(all(report[k]==blue[k] for k in ('api_count','archive','boots','hardware','image','inputs',
                                          'model','release','run','scope','tp'))
         and all(index[k]==report[k] for k in ('wheel','installed','software_commit'))
         and report['model_release']==index['manifest']
         and len(blue['boots'])==len(set(blue['boots']))==2 and blue['api_count']==1,
         'BLUE_IDENTITY')
    external=index['manifest'] is not None
    if external:
        manifest=index['manifest']
        need(manifest['source']=='external' and manifest['profile']=='q4'
             and manifest['digest']==manifest['effective'] and blue['tp']==[[0],[1]],
             'BLUE_MODEL')
    else:
        need(index.get('external') is False and blue['tp']==[[0,1]]
             and index['stage']=='BLUE_SINGLE_GROUP_TP2', 'BLUE_SINGLE')
    release=blue['release']
    count=len(index['cycles'])
    need(release['exit']==0 and release['removed'] is True and count>0
         and release['completed']==count==len(report['cycles']), 'BLUE_RELEASE')
    operations=set()
    seen={}
    for i,(row,raw) in enumerate(zip(index['cycles'],report['cycles'],strict=True),1):
        name=raw['variant']
        target=roster['entries'].get(name)
        need(target and target['recovery']=='ONLINE_CHECK_REQUIRED'
             and (external or target['protocol']=='q4-dp-sum')
             and target['public']==raw['public']==row.get('public',row.get('name'))
             and row.get('variant',name)==name and row.get('row',target.get('historical_primary',target['primary']))==
                 target.get('historical_primary',target['primary']),
             'BLUE_VARIANT')
        pair=raw['operation']
        need(i==row['generation']==raw['generation'] and row['entry']==raw['program']
             and pair==row.get('operation',row.get('operations')) and len(pair)==len(set(pair))==2
             and operations.isdisjoint(pair), 'BLUE_OWNER')
        operations.update(pair)
        need(all(row[k] is True for k in ('actual_reads','audited','continued','clean_verified'))
             and raw['continued'] is True and raw['states_restored'] is True
             and raw['qualification_granted'] is False, 'BLUE_RECOVERY')
        on,off=raw['changed'],raw['restored_equal']
        need(all(type(v) is bool for v in (*on,*off)) and len(on)==len(off)==row['comparisons']>0
             and sum(on)==row['changed'] and sum(off)==row.get('restored_equal',row.get('off_equal')),
             'BLUE_OUTCOMES')
        seen.setdefault(name,[]).append(row['entry'])
    need(all(entries==['dcat','dcatpfi-registry'] for entries in seen.values()),'BLUE_ENTRIES')
    return dict(window=index['window'],run=blue['run'],wheel=index['wheel'],installed=index['installed'],
                client=index['client'],profile=blue['tp'],external=external,
                names=sorted(seen),primary=sorted({roster['entries'][k]['primary'] for k in seen}),
                cycles=count,archive=blue['archive'],review_sha256=index['replay_sha256'],
                field_device=False,qualification_granted=False)


def _sheet(records):
    table=io.StringIO()
    csv.writer(table).writerows(records)
    return table.getvalue().encode('utf-8-sig')


def current_tables(service,records,roster,history,tp1,*,case_data=None):
    """One operation per public selector. A shared historical label adds no operation."""
    from tools.service_validation.contract_trace import OPERATOR_CASES,OPERATOR_CASES_SHA,operator_cases,operator_note
    if case_data is None:
        case_data=(service/OPERATOR_CASES).read_bytes()
    need(sha256(case_data).hexdigest()==OPERATOR_CASES_SHA,'KIT_OPERATOR_CASE_ARCHIVE')
    cases=operator_cases(loads(case_data),digest(service/'causal-inputs.json'))
    entries=roster['entries']
    by_name={r['internal']:r for r in records}
    seen={}
    for fact in history:
        for name in fact['names']:
            need(name in entries and name not in seen,'KIT_HISTORY_OVERLAP')
            seen[name]=fact
    need(len(history)==10 and len({x['wheel'] for x in history})==9 and len(seen)==28
         and len({entries[k]['historical_primary'] for k in seen})==24,'KIT_HISTORICAL_SCOPE')
    need(len(tp1)==len(set(tp1))==29 and set(tp1)=={
        key for key,v in entries.items() if v['primary'] not in (12,19,23,38,39)},'KIT_LAYOUT')
    source=loads((service.parent/'active41-q4.json').read_bytes())['rows']
    recorded=loads((service/'matmul-shape34.json').read_bytes())
    original=recorded['original']
    need(recorded['row']==34 and recorded['runtime_entry'] is None
         and recorded['qualification_granted'] is False and recorded['model_binding'] is None
         and recorded['previous_source_index']==digest(service/'matmul-source34.json')
         and recorded['source_sha256']=='2757d95d0f0867b7a1e1e57bee2c91fc4b1fb4dac7dc8d0bceef5bc19f0db440'
         and original['bias']=='not_listed' and original['platform']=='310P'
         and original['matmul_ordinal']==134 and original['x']==[201,11008]
         and original['weight']==[11008,4096] and original['output']==[201,4096],
         'KIT_MATMUL_RECORD')
    with (service/'declared-blue-41.csv').open(encoding='utf-8-sig',newline='') as f:
        ledger=list(csv.reader(f))[1:]
    need([r['row'] for r in source]==list(range(1,42)) and len(ledger)==41,'KIT_41')
    scope=[['库行','需求','DP2×TP2 静态声明','公开操作','部署语义和读者','历史参考','历史边界',
            '本候选待核','同版精准设备','黄区四成员及 ELF','资格','DP2×TP1 静态声明','关联来源（不重复计数）','独立变体或证据边界']]
    limits={
        2:'普通权重与 W4 专家分别登记。联合模式只读，未授权写入或重启',
        9:'仅可见生产者。融合 W2 浮点源不可见时分层排除',
        11:'仅可见生产者。融合 W2 浮点源不可见时分层排除',
        21:'W8/W4 联合模式只读。需重启不能记作在线清理',
        24:'本包为重复计数器。其他模型指数噪声独立',
        31:'F36 固定倍率与 31-B 独立。31-B 仅改共享包中主投影实际读取的前驱尺度，索引仍读本步。31-A 图退化未开放。',
        34:'310P 盘古 7B 第 134 个 MatMul 有形状证据。未提供原张量或编译记录。不能据此准入 Qwen4',
        38:'本秩 INT8 往返再 BF16 SUM。无历史三值 Native 或 INT8 传输资格',
        40:'完整 KV。单 K 的 kv.misdirect.previous_seed 仅作历史对照',
    }
    for ref,item in zip(source,ledger,strict=True):
        n=ref['row']
        names=sorted(e['public'] for e in entries.values() if e['primary']==n)
        archived=sorted(e['public'] for k,e in entries.items()
                        if e['historical_primary']==n and k!=PREDECESSOR)
        state='静态可导出' if archived else ('联合只读' if n in (2,21) else '未开放')
        need(len(item)==36 and item[:2]==[str(n),ref['fault']] and item[29:31]==
             [state,' / '.join(archived) or '未导出'] and item[34]=='未实测'
             and item[35]==('待现场验证' if archived else '无执行资格'),'KIT_LEDGER')
        item=item.copy()
        if n in (10,15,27):
            state=item[29]='静态可导出'
            item[30]=' / '.join(names)
            item[31]={10:'逐行尺度高估后重编码',15:'同批多请求共用动态尺度',27:'私有视图断开别名，写回丢失'}[n]
            item[27]='按原始编号核对实际首读'
            item[32:36]=['按实际请求核对','核对有效行与恢复','未实测','待现场验证']
        if n == 35:
            need(not names, 'KIT_ROW35')
            item = item.copy()
            item[1] = requirement(ref)
            item[31] = '仅离线诊断，未开放'
        if n in (16,17,26,28):
            item=item.copy()
            item[31]={
                16:'Conv3d 输入、权重与偏置的私有 FP16 操作数截尾 → 投影与位置加法。未证内部累加精度',
                17:'普通 Conv3d 输入上、左补零 → 投影与位置加法。非转置卷积输出异常复现',
                26:'正常 QSA 输出 → 私有残差替换 → combine_and_mix。未重定向生产者地址',
                28:'首四有效键贡献参与分母重算 → 门控与 o_proj。未证核内物理跨块重放',
            }[n]
        if n==20:
            item=item.copy()
            item[31]='同请求前一位置的输入码 → 文本投影。同一图像段的相邻补丁 → 视觉投影，单补丁无供体'
        if n==34:
            item=item.copy()
            item[31]=f"X {original['x']} × W {original['weight']} → {original['output']}，加数仅按实图核对"
            item[32]='原案报告了开关差异，尚未核到具体 pass 与转换位置'
            item[33]='同节点同输入比较 binary、online 与 online_off 的内核、转换和首读'
        if n==31:
            item=item.copy()
            item[30]=' / '.join(names)
            item[31]='F36 在消费端将尺度乘 1/256。31-B 仅主 QMM 取同请求、同代、同生产者前一连续位置的原尺度'
            item[32]='F36 有历史双入口证据。31-B 的 dev225 单引擎 TP2 dcat 专项 qprod225a 与修复算子复采 qprod225bfix31 不作本版双入口证据'
            item[33]='F36 单验倍率关系。31-B 在两个 TP 组分别验证跨步实收、索引不变及历史释放。31-A 图退化未开放'
        blue=sorted(entries[k]['public'] for k in tp1 if entries[k]['primary']==n)
        related=sorted(e['public'] for e in entries.values() if n in e['sources'][1:])
        for case in cases.get(('q4',n),()):
            limits[n]=limits.get(n,'')+operator_note(case)
        from fault_injection.b3.catalogue import AUGUST_TITLES
        scope.append([item[0],AUGUST_TITLES[n],*item[29:32],item[27],*item[32:36],'未授予',
                      ' / '.join(blue) or ('缺少 TP 多成员边界' if names else state),
                      ' / '.join(related),limits.get(n,'')])
    # Respect the original approved sequence, with each variant named explicitly.
    sequence=[9,18,20,11,10,15,31,37,6,22,30,14,27,40,7,13,41,3,12,19,23,24,39,26,28,16,17,32,38]
    need(sorted(sequence)==roster['primary_rows'],'KIT_ORDER')
    def stage(key):
        row=entries[key]
        # The image predecessor is a separate 5c exercise from the text path.
        if row['primary']==20 and row['protocol']=='visual':
            return sequence.index(32),1,row['public']
        return sequence.index(row['primary']),int(key==PREDECESSOR),row['public']
    order=sorted(entries,key=stage)
    ops=[['序号','主行','公开名','原语','语义版本','模式','参数','协议','ELF 别名','注册表参数',
          '恢复约定','旧版双入口窗','旧版 wheel SHA256','旧版真实 TP 组','DP2×TP1 静态存在',
          '本候选双入口','现场 ELF','内部操作','全部来源行']]
    for i,k in enumerate(order,1):
        row=by_name[k]
        op=row['operation']
        prior=seen.get(k,{})
        ops.append([i,entries[k]['primary'],row['public'],op['primitive_id'],op['semantic_version'],
                    op['mode'],json.dumps(op['gain']),row['task'],row['alias'],row['registry']['enable'][2],
                    row['recovery'],prior.get('window','无该序列记录'),prior.get('wheel',''),
                    json.dumps(prior['profile']) if prior else '','是' if k in tp1 else '否','待实测','待实测',k,
                    '/'.join(map(str,entries[k]['sources']))])
    return [entries[k]['public'] for k in order],_sheet(scope),_sheet(ops)


def prior_r3(service,windows,records,wheel):
    """Link the frozen R3 run index without copying its inputs or assigning credit."""
    final=loads((service/'qprod228ka-index.json').read_bytes())
    known={r['public']:r['task'] for r in records}
    pending={k for k,v in known.items() if v=='q4-dp-head'}
    need(final['wheel']!=wheel and set(final['blue_pending'])==pending
         and set(final['blue_done'])==set(known)-pending-{'vision.operand_quant'},'KIT_PRIOR_SCOPE')
    evidence=[]
    seen=set()
    for window,d in sorted(windows.items()):
        need(re.fullmatch('qprod228[a-z]+',window),'KIT_PRIOR_WINDOW')
        index=loads(read(service/(window+'-index.json'),d))
        run=loads(read(service/(window+'-review.json'),index['replay_sha256']))
        release=run['release']
        need(index['window']==window and index['kit']==final['kit']
             and all(run[k]==index[k]==final[k] for k in ('wheel','installed'))
             and all(index[k] is False for k in ('persistent_write','field_device','field_elf_verified',
                                                  'qualification_granted','published'))
             and index.get('release',index.get('blue',{}).get('release'))==release
             and release['removed'] is True and release['exit']==0
             and release['completed']==len(run['cycles'])==len(index['cycles'])>0,'KIT_PRIOR_IDENTITY')
        entries={}
        for entry,cycle in zip(index['cycles'],run['cycles'],strict=True):
            public=entry['public']
            need(public in known and public==cycle['public']
                 and entry.get('entry',entry.get('program'))==cycle['program']
                 and entry['continued'] is True and entry.get('clean_verified',entry.get('states_restored')) is True
                 and run['tp']==([[0,1]] if known[public]=='q4-dp-sum' else [[0],[1]]),
                 'KIT_PRIOR_CYCLE')
            entries.setdefault(public,[]).append(cycle['program'])
        need(seen.isdisjoint(entries) and all(sorted(x)==['dcat','dcatpfi-registry']
             for x in entries.values()),'KIT_PRIOR_ENTRIES')
        seen.update(entries)
        evidence.append(dict(window=window,index_sha256=d,replay_sha256=index['replay_sha256'],
                             tp=run['tp'],entries=entries))
    need(seen==set(final['blue_done']),'KIT_PRIOR_MISSING')
    return dict(previous_kit=final['kit'],previous_wheel=final['wheel'],windows=evidence,
                pending=sorted(pending|{'vision.operand_quant'}),current_wheel_tested=False,qualification_granted=False)


def _current(service,artifacts,review_commit,build_info,check,summary,records,files):
    from tools.service_validation.paired_q4 import arguments,BATCH_LIMITS
    from .paired_prepare import launch_template
    archive=service/'paired-binding-dev179.json'
    old=loads(read(archive,'d741b92af613eaee24410998b75d21a1a415d70444b45fbf9df82b54fce187bf'))
    roster=declared_delta(old,records)
    facts=loads((artifacts/'offline.json').read_bytes())
    require_hash=check['implementation']
    rollback=loads(read(artifacts/'installed-rollback.json',facts['rollback_record']))
    need(rollback['current']==summary['wheel'] and rollback['previous']==facts['rollback_wheel']
         and rollback['current']!=rollback['previous']
         and [x['stage'] for x in rollback['checks']]==
             ['empty','clean','uninstalled','prior','upgrade','rollback','removed']
         and rollback['checks'][-1]['files']==0,'KIT_ROLLBACK')
    need(loads(files['q4.model.json'])['projection']['metadata']==facts['metadata']
         and check['model_release']['digest']==check['model_release']['effective']
         and check['model_release']['profile']=='q4' and check['field_elf_proven'] is False
         and check['cfe_sha256']==loads(files['field/commands.json'])['cfe_sha256'],
         'KIT_CURRENT_IDENTITY')
    need(facts['wheel']==summary['wheel'] and facts['installed']==require_hash
         and facts['client']==summary['client'] and facts['model']==check['model_release']['digest']
         and facts['external_check']==check and facts['rollback'] is True and not facts['device']
         and facts['commands']==check['commands_sha256'] and facts['cfe']==check['cfe_sha256']
         and facts['negative']==dict(old_model='MODEL_MANIFEST_CONTRACTS',digest='MODEL_MANIFEST_DIGEST',
              task='MODEL_MANIFEST_DEPLOYMENT',commands='FIELD_CFE_IDENTITY',cfe='FIELD_CFE_IDENTITY'),
         'KIT_OFFLINE')
    history=[]
    for filename in sorted(service.glob('qprod2*index.json')):
        index=loads(filename.read_bytes())
        if index.get('blue_device_proven') and index['window'] in facts['history']:
            need(filename.name==index['window']+'-index.json','KIT_HISTORY_INDEX')
            proof=blue_evidence(roster,index,(service/(index['window']+'-review.json')).read_bytes())
            need(proof['wheel']!=summary['wheel'],'KIT_VERSION_BOUNDARY')
            history.append(dict(proof,index_sha256=digest(filename)))
    need(len(set(facts['history']))==len(facts['history'])==len(history),'KIT_HISTORY')
    from tools.service_validation.contract_trace import OPERATOR_CASES
    files[OPERATOR_CASES]=(service/OPERATOR_CASES).read_bytes()
    files['matmul-shape34.json']=(service/'matmul-shape34.json').read_bytes()
    order,scope,ops=current_tables(service,records,roster,history,facts['tp1'],
                                   case_data=files[OPERATOR_CASES])
    tests={}
    for group in ('group-replay','startup-roles','package'):
        path=artifacts/(group+'.json')
        result=loads(path.read_bytes())
        need(result['sha']==require_hash and result['tests']>0 and
             result['skipped']==result['errors']==result['failures']==0,'KIT_TEST')
        need(not any(set(prev['suites']) & set(result['suites']) for prev in tests.values()),'KIT_TEST_DUPLICATE')
        tests[group]=dict(result,receipt=digest(path))
    need(any('test_declared_head' in result['suites'] for result in tests.values()),
         'KIT_HEAD_DELIVERY_TEST')
    files['prior-r3.json']=compact(prior_r3(service,facts['prior_windows'],records,summary['wheel']))
    files.update({'scope-41.csv':scope,'operations-34.csv':ops,'history.json':compact(history),
                  'offline.json':compact(facts),'README.md':(service/'declared-current.md').read_bytes()})
    argv=['vllm',*arguments('@MODEL@',19789)]
    argv[argv.index('--port')+1]='@PORT@'
    kit=dict(schema='declared-review.2',product=build_info['commit'],tools=review_commit,
             version=check['version'],wheel=build_info['wheel'],wheel_sha256=summary['wheel'],
             installed=require_hash,model_sha256=check['model_release']['digest'],client_sha256=summary['client'],
             argv=argv,batch_limits=list(BATCH_LIMITS),order=order,roles=check['task'],tests=tests,
             head_delivery_sample='first_selected_v1',
             authority=None,blue_device=None,field_device=None,qualification_granted=False,
             field_elf_proven=False,history=dict(tasks=digest(archive),blue='history.json',previous='prior-r3.json'),
             commands=roster['names'],actions=roster['actions'],primary_rows=roster['primary_rows'],
             files={k:sha256(v).hexdigest() for k,v in files.items()})
    for limit in BATCH_LIMITS:
        need(launch_template(kit,'/local',19789,limit)==
             ['vllm',*arguments('/local',19789,max_batched_tokens=limit)],'KIT_BATCH')
    files['kit.json']=compact(kit)
    files['SHA256SUMS']=''.join(sha256(data).hexdigest()+'  '+path+'\n'
                                for path,data in sorted(files.items())).encode()
    return files


def pack(files, output):
    with zipfile.ZipFile(output, 'x') as archive:
        for path, data in sorted(files.items()):
            entry = zipfile.ZipInfo(path, date_time=(2026,12,21,0,0,0))
            entry.create_system = 3
            entry.external_attr = 0o100600 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return dict(archive=digest(output), members=len(files), checksums=sha256(files['SHA256SUMS']).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('service20','artifacts','output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--unified-tools-commit',help='Build the current external Q4 kit at this reviewed tools revision.')
    args = parser.parse_args()
    files=(declared(args.service20,args.artifacts,review_commit=args.unified_tools_commit,unified=True)
           if args.unified_tools_commit else assemble(args.service20,args.artifacts))
    print(json.dumps(pack(files,args.output)))
