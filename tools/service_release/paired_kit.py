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
    args = parser.parse_args()
    print(json.dumps(pack(assemble(args.service20, args.artifacts), args.output)))
