"""Reconcile offline image and unarmed discovery evidence. Never issue a service command."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
import zipfile

from tools.service_validation.visual_repeat import replay


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def negative(data, *flags):
    for key in flags:
        require(data.get(key) is False, 'UNPROVEN_OFF_' + key)


def paired_test_receipt(raw, cases, software):
    """Check the separate DP2 and POSIX run against the ordered test manifest."""
    require(cases and len(set(cases)) == len(cases) and
            all(re.fullmatch(r'test_\w+\.\w+\.test_\w+', n) for n in cases), 'PAIR_NAMES')
    text, separator, _ = raw.decode('utf-8').partition('Framework plugins ')
    require(separator and re.fullmatch('[0-9a-f]{64}', software), 'PAIR_INSTALL')
    marker = f'PAIR_CPU_PASS {len(cases)} {software}\n'
    require(text.count('PAIR_CPU_PASS') == 1 and text.count(marker) == 1, 'PAIR_MARKER')
    lines = text.replace(marker, '').splitlines()
    summaries = [i for i,line in enumerate(lines) if line.startswith('Ran ')]
    require(len(summaries) == 2 and not any(line.startswith(('FAILED','ERROR:','FAIL:')) for line in lines),
            'PAIR_SUMMARY')
    a,b = summaries
    require(re.fullmatch(rf'Ran {len(cases)} tests in [0-9]+[.][0-9]+s', lines[b])
            and lines[b+1:b+3] == ['', 'OK'], 'PAIR_SUMMARY')
    # IsolatedAsyncioTestCase may log slow callbacks between the case and "ok".
    # Keep the raw stream and accept only that exact diagnostic at this point.
    records = '\n'.join(lines[a+3:b])
    diagnostic = r'(?m)(?:^|(?<= \.\.\. ))Executing <(?:Task|Handle) [^\n]+> took [0-9]+[.][0-9]+ seconds\n'
    clean, warnings = re.subn(diagnostic, '', records)
    named = [line for line in clean.splitlines() if line.startswith('test_') and ' (' in line]
    require(named == [f'{name.split(".")[-1]} ({name}) ... ok' for name in cases], 'PAIR_RESULTS')
    return dict(passed=cases, slow_callbacks=warnings, installed_content=software)


def variant_test_receipt(raw, expected, *, pair=None):
    """Match the named unittest results across the two container output streams."""
    names=sorted(expected)
    require(names and len(set(names))==len(names)
            and all(re.fullmatch(r'test_[a-zA-Z0-9_]+', n) for n in names), 'TEST_NAMES')
    marker='LOCAL_VARIANTS_PASS '+str(len(names))
    text=raw.decode('utf-8')
    before,separator,_=text.partition('Framework plugins ')
    require(separator and before.count('LOCAL_VARIANTS_PASS')==1 and
            before.count(marker+'\n')==1, 'TEST_MARKER')
    # Docker can insert the single stdout record after the test name but
    # before unittest emits "ok" to stderr. Do not reorder either stream.
    prefix=before.partition(marker+'\n')[0]
    require(not prefix or prefix.endswith(('\n',' ... ')), 'TEST_INTERLEAVE')
    lines=before.replace(marker+'\n','').splitlines()
    results=[line for line in lines if '.LocalVariant.' in line]
    require(results==[f'{n} (<run_path>.LocalVariant.{n}) ... ok' for n in names], 'TEST_CASES')
    summaries=[i for i,line in enumerate(lines) if line.startswith('Ran ')]
    if pair is not None:
        paired_test_receipt(raw, pair['cases'], pair['software'])
    require(len(summaries)==(2 if pair else 1) and re.fullmatch(rf'Ran {len(names)} tests in [0-9]+[.][0-9]+s',
            lines[summaries[0]]) and lines[summaries[0]+1:summaries[0]+3]==['','OK'] and
            not any(line.startswith(('FAILED','ERROR:','FAIL:')) for line in lines), 'TEST_SUMMARY')
    return dict(passed=names,interleaved=prefix.endswith(' ... '))


def reconcile_image_log(raw, proof, wheel_name, test_names, *, v41, pair=None):
    """Bind a DP2 installation report to the sole static probe and its test run."""
    require(digest(raw) == proof.get('archive'), 'LOG_DIGEST')
    lines = raw.splitlines()
    required = ['static_image.py', 'test_replica_variants.py', 'tp8_preflight21.py', wheel_name]
    if v41:
        required.append('v41_roles45.py')
    if pair is not None:
        require(pair['files'] and proof.get('test_files') == pair['files'], 'PAIR_FILES')
        required.extend(pair['files'])
    checks = [line.decode() for line in lines if line.endswith(b': OK')]
    require(sorted(checks) == sorted(name + ': OK' for name in required), 'LOG_INPUTS')
    results = [line[9:] for line in lines if line.startswith(b'STATIC41 ')]
    require(len(results) == 1, 'LOG_PROBES')
    # Compare the serialized payload so that JSON false/true cannot stand for 0/1.
    wrapper = {'archive', 'image', 'lookup', 'variant_probe', 'wheel', 'probe_sha256',
               'variant_tests', 'test_receipt', 'torchcodec_missing'}
    if pair is not None:
        wrapper.update(('paired_receipt','test_files'))
        require(paired_test_receipt(raw, pair['cases'], pair['software']) == proof.get('paired_receipt'),
                'PAIR_LOG')
    recorded = {k: v for k, v in proof.items() if k not in wrapper}
    require(json.dumps(recorded, sort_keys=True, allow_nan=False).encode() == results[0], 'LOG_PAYLOAD')
    receipt = variant_test_receipt(raw, test_names, pair=pair)
    require(proof.get('test_receipt') == receipt and
            proof.get('variant_tests') == len(receipt['passed']), 'LOG_TESTS')
    require(proof.get('torchcodec_missing') is (b"No module named 'torchcodec'" in raw),
            'LOG_CODEC')


def tracker(log):
    # Count warnings, not objects proven to survive process teardown.
    pattern = rb'UserWarning: resource_tracker: There appear to be (\d+) leaked (\w+) objects'
    counts = {}
    for n, key in re.findall(pattern, log):
        name = key.decode('ascii')
        counts[name] = counts.get(name, 0) + int(n)
    return counts


def source_check(files, wheel_files):
    require(files and all(wheel_files.get(k) == v for k, v in files.items()), 'IMPLEMENTATION')


def check_expert_config(record, tp, wheel_files, expected_config):
    """Bind a synthetic property check to both the framework and the adapter."""
    require(type(tp) is int and tp in (1, 2, 8) and isinstance(record, dict)
            and record.get('synthetic') is True and record.get('initialized_group') is False
            and record.get('observed_dispatch') is False, 'EXPERT_SCOPE')
    require(isinstance(expected_config, str) and re.fullmatch('[a-f0-9]{64}', expected_config)
            and record.get('framework') == expected_config, 'EXPERT_FRAMEWORK')
    adapter = record.get('adapter')
    require(isinstance(adapter, str) and re.fullmatch('[a-f0-9]{64}', adapter)
            and wheel_files.get('fault_injection/b3/service_moe.py') == adapter, 'EXPERT_ADAPTER')
    expected = [
        dict(tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0, dp_size=2,
             dp_rank=slot // tp, ep_size=2 * tp, ep_rank=slot, sp_size=sp,
             is_sequence_parallel=sp > 1, all2all_backend='allgather_reducescatter')
        for sp in sorted({1, tp}) for slot in range(2 * tp)
    ]
    # Reject boolean rank aliases (False == 0) and missing or extra members.
    records = record.get('layouts')
    require(isinstance(records, list) and records == expected and
            all(type(row[k]) is type(value) for row, want in zip(records, expected)
                for k, value in want.items()), 'EXPERT_CONFIG')
    return len(expected)


def verify_static_names(proof,recipes):
    """A historical site map is not a new command template."""
    require(proof['roles']['public']==recipes and type(proof['cfe']) is int,'ROLE_MAP')
    if 'cfe_public' not in proof:
        require(proof['cfe']==len(recipes),'ROLE_MAP')
        return
    from dcatpfi_tools.b3_public_names import SAMPLING_COMPAT,sampling_public
    from fault_injection.b3.service_catalogue import SAMPLING_NAME,SAMPLING_BINDINGS
    names=dict(recipes)
    require(names.pop(SAMPLING_COMPAT,None)==SAMPLING_NAME,'SAMPLER_MAP')
    for model in SAMPLING_BINDINGS:
        public=sampling_public(model)
        require(public not in names,'SAMPLER_MAP')
        names[public]=SAMPLING_NAME
    require(proof['cfe_public']==names and len(names)==proof['cfe'],'CFE_MAP')


def inspect_static(proof, image, wheel, recipes, wheel_files, v41, *, dp2_sources=None, development=False,
                   expert_config_sha256=None):
    require(type(development) is bool and (not development or (not v41 and dp2_sources is not None)),
            'DEVELOPMENT_SCOPE')
    negative(proof, 'plugin', 'control_started', 'trial', 'devices_used', 'loaded_model',
             'qualified', 'actual_field_parameters_verified', 'actual_routing_proven')
    require(proof['wheel'] == wheel and proof['image'] == image, 'STACK')
    require('dcatpfi_service' not in proof['framework_plugins'], 'PLUGIN')
    roles = proof['roles']
    negative(roles, 'bound')
    verify_static_names(proof,recipes)
    require(roles['files'] and all(i['matched'] is True for i in roles['files'].values()), 'SOURCE')
    required_files = {'dcatpfi_tools.service_discovery', 'dcatpfi_tools.service_encoder',
                      'fault_injection.b3.service_visual_site', 'fault_injection.b3.service_worker'}
    if dp2_sources is None:
        require('dp2' not in proof, 'UNEXPECTED_DP2')
    else:
        required_files.update(('dcatpfi_tools.service_replicas','dcatpfi_tools.service_transition_evidence'))
        dp = proof['dp2']
        negative(dp, 'engine_invoked','lb_proven','weight_revision_proven')
        tp = 1 if development else 8 if v41 else 2
        require(dp.get('development_only', False) is development, 'DEVELOPMENT_SCOPE')
        if development:
            require(dp['effective_sp'] is None and dp['capacity_proven'] is False and
                    dp['executor']=='mp' and dp['port']==18001, 'DEVELOPMENT_FACTS')
            from tools.service_validation.static_image import read_only_args
            require(proof['argv']==read_only_args(False,True,development=True), 'DEVELOPMENT_ARGS')
        require(all(type(dp[k]) is int for k in ('dp','tp','ep_expected')) and
                dp['dp']==2 and dp['tp']==tp and dp['ep_expected']==tp*2 and
                dp['ep_observed'] is None, 'DP2_LAYOUT')
        require(set(dp2_sources)=={'vllm.v1.engine.core_client','vllm.distributed.parallel_state'}
                and dp['sources']==dp2_sources,'DP2_SOURCE')
        args = proof['argv']
        for key,expected in (('--tensor-parallel-size',str(tp)),('--data-parallel-size','2'),
                             ('--data-parallel-size-local','2'),
                             ('--worker-extension-cls','dcatpfi_tools.service_discovery.ReadOnlyWorker'),
                             ('--middleware','dcatpfi_tools.service_discovery.Discovery')):
            require(args.count(key)==1 and args[args.index(key)+1]==expected, 'DP2_ARGUMENT')
        require(args.count('--enable-expert-parallel')==args.count('--enforce-eager')==1,'DP2_ARGUMENT')
    require(set(proof['software']) == required_files, 'STATIC_FILES')
    source_check({k.replace('.', '/') + '.py': v for k, v in proof['software'].items()}, wheel_files)
    cfg = proof['parsed']
    extra = {}
    if v41:
        full = cfg['full']
        negative(full, 'bound', 'loaded_model', 'device_used', 'qualification_granted', 'actual_routing_proven')
        fields = full['fields']
        require(full['reference_match'] and cfg['source'] == full['metadata']['config.json']
                and full['first_index_source'] == min(fields['index_source_layer_ids'])
                and len(full['projected_roles']) == fields['num_hidden_layers'], 'REFERENCE')
        extra = dict(metadata=full['metadata'], layers=fields['num_hidden_layers'],
                     first_source=full['first_index_source'], roles_sha256=full['role_sha256'])
    if dp2_sources is not None:
        extra['dp2'] = proof['dp2']
    if expert_config_sha256 is not None or 'expert_config' in proof:
        require(dp2_sources is not None, 'EXPERT_SCOPE')
        extra['synthetic_layouts'] = check_expert_config(
            proof.get('expert_config'), tp, wheel_files, expert_config_sha256)
    return dict(scope=proof['scope'], image=image, config=cfg['source'], files=len(roles['files']),
                cfe_sections=proof['cfe'], loaded=False, runtime_dispatch=False, **extra)


def confirm_workers(startup, final, mapped, install, wheel_files):
    group = startup['members']
    require(group and len(group) == len(set(group)) and group == final['members'], 'GROUP')
    for key in ('identity', 'status', 'sites'):
        for snapshot in (startup, final):
            require([it['rank'] for it in snapshot[key]] == group, 'ORDER_' + key)
    for snapshot in (startup, final):
        negative(snapshot, 'plugin', 'bindings', 'calls_observed', 'qualification_granted')
    for field in ('sites', 'identity'):
        require(startup[field] == final[field], 'CHANGED_' + field)
    require(final['phase'] == 'before_stop', 'PHASE')
    # Library inventories are sorted for serialization. Resolve by rank, not by file order.
    ep = final['identity'][0]['ep']
    require(ep is None or (len(ep) == len(group) and set(ep) == set(group)), 'EP_MEMBERSHIP')
    if 'tp' in mapped:
        require(mapped['tp'] == group and mapped['ep'] == (ep or []), 'MAPPED_GROUP')
    ids = {it['rank']: it['pid'] for it in final['identity']}
    require(len(set(ids.values())) == len(group) == len(mapped['ranks']) and
            {row['rank']: row['pid'] for row in mapped['ranks']} == ids, 'PROCESS_MAP')
    require(len({it['boot'] for it in final['identity']}) == len(group), 'DUPLICATE_BOOT')
    workers = []
    for n, ident in enumerate(final['identity']):
        negative(ident, 'plugin', 'measure')
        require(ident['tp'] == group and ident['ep'] == ep and ident['eager'], 'WORKER')
        software = ident['software']
        source_check(software['loaded'], wheel_files)
        require('dcatpfi_tools/service_discovery.py' in software['loaded'], 'DISCOVERY_MISSING')
        require(all(software[k] == install[k] for k in ('version', 'sha256')), 'INSTALL')
        for snapshot in (startup, final):
            status = snapshot['status'][n]
            site = snapshot['sites'][n]
            require(status['ok'] and site['ok'] and ident['boot'] == site['boot'] == status['boot'], 'BOOT')
            require(status['binding'] is None and status['trace'] is None and
                    status['report']['idle'] and status['report']['pins'] == 0, 'IDLE')
            enc = status['encoder']
            caches = enc['caches']
            if 'encoder_outputs' in caches:
                require(type(enc.get('request_inputs')) is int and enc['request_inputs'] == 0, 'PENDING')
            else:
                require('encoder_cache' in caches and caches.get('_pending_encoder_cache_copies') == 0,
                        'PENDING')
        workers.append(dict(rank=ident['rank'], boot=ident['boot'], pid=ident['pid'],
                            loaded_files=len(software['loaded']), encoder_before_stop=status['encoder']))
    return workers


def raw_window(root, tag, review):
    path = root / ('dcat-blue-1215-service-' + tag) / 'evidence.tar.gz'
    require(digest(path.read_bytes()) == review['archive'], 'ARCHIVE')
    with tarfile.open(path, 'r:gz') as archive:
        names = [m.name for m in archive if m.isfile() and m.name.startswith('device/')]
        require(len(set(names)) == len(names), 'DUPLICATE_MEMBER')
        data = {k: archive.extractfile(k).read() for k in names}
    require(review['guard_ended'] and review['release']['removed'] and review['release']['exit'] == 0
            and review['release']['reason'] == 'completed' and review['device']['result'] == 'FINISHED'
            and review['release'] == json.loads(data['device/release.json']), 'RELEASE')
    negative(review, 'qualification_granted')
    warnings = tracker(data['device/trial.log'])
    require(bool(warnings) == review['cleanup_warning'], 'TRACKER')
    return data, warnings


def read_window(root, tag, report, repeat, mapped, build, image, wheel_files, visual):
    data, warnings = raw_window(root, tag, report)
    require(report['build'] == build and mapped['wheel'] == build['sha256']
            and report['device']['image'] == image == mapped['image'], 'BUILD')
    negative(mapped, 'actual_operator_execution', 'qualification_granted')
    desc = report['image_discovery']
    negative(desc, 'qualification_granted', 'trial', 'observed_calls')
    negative(report['discovery_preflight'], 'plugin')
    require(desc['no_control'] and desc['idle_before_stop'] and
            'dcatpfi_service' not in report['discovery_preflight']['framework_plugins'], 'SCOPE')
    start_raw = data['device/discovery-startup.json']
    final = json.loads(data['device/discovery-final.json'])
    require(final['startup_sha256'] == digest(start_raw), 'STARTUP')
    workers = confirm_workers(json.loads(start_raw), final, mapped, report['installed'], wheel_files)
    require(desc['encoder_end'] == [w['encoder_before_stop'] for w in workers], 'ENCODERS')
    require(replay(data, report) == repeat, 'PAIRING')
    require(set(desc['candidates']) == set(visual.values()), 'CANDIDATES')
    results = {}
    for name, key in visual.items():
        sites = [x['sites'][key] for x in final['sites']]
        cand = desc['candidates'][key]
        require(cand['site'] == [s['site'] for s in sites] and
                cand['witnesses'] == [s['witness'] for s in sites] and
                cand['reason'] == {str(x['rank']): x['sites'][key]['reason'] for x in final['sites']},
                'SITE')
        require(cand['matched'] == all(s['reason'] == 'ValueError SERVICE_READ_ONLY' for s in sites),
                'MATCH')
        results[name] = dict(cand, operations=[s['dispatch']['operation'] for s in sites],
                             observed_calls=False, active_trial=False)
    proof = dict(archive=report['archive'], runtime=final['identity'][0]['runtime'],
                 model=report['model'], inputs=report['inputs'], image=image, workers=workers,
                 responses=desc['response_count'], images=desc['unique_images'],
                 warnings=warnings, no_process_after=report['no_process_after'],
                 idle_before_stop=True, cache_invalidation_proven=False, trial=False,
                 repeat=dict(pairs=len(repeat['pairs']), changed=repeat['token_changed'],
                             scored=repeat['scored'], phase=repeat['phase']))
    return proof, results


def matrix_rows(matrix, active, picks, model):
    require([x['row'] for x in matrix['rows']] == list(range(1, 42)), 'LIBRARY')
    rows = []
    history = set()
    for item in matrix['rows']:
        n = item['row']
        entries = []
        for name, value in active.items():
            profile = value['profiles'][model]
            contract = profile.get('contract', value['semantic'])
            if contract['row'] != n:
                continue
            previous = [r['window'] for r in item['installed_closures'] if r['public'] == name]
            if previous:
                history.add(name)
            require(contract['name'] == value['source'], 'WRONG_CONTRACT')
            entry = dict(name=name, version=contract['semantic_version'], recipe=value['source'],
                         adapter=profile.get('version', contract['adapter_version']),
                         historical_windows=previous, trial_proven_here=False,
                         consumer_required=profile.get('role_reader') or contract['consumer'])
            if name in picks:
                entry['visual_discovery'] = picks[name]
            entries.append(entry)
        require(all(c['public'] in {r['name'] for r in entries} for c in item['installed_closures']),
                'WRONG_ROW')
        rows.append(dict(row=n, entries=entries, active_rule=item.get('active_rule')))
    require(len(active) == sum(len(r['entries']) for r in rows), 'UNMAPPED')
    summary = matrix['installed_summary']
    require(len(history) == summary['variants'] and
            [r['row'] for r in rows if any(s['historical_windows'] for s in r['entries'])] == summary['rows'],
            'HISTORY')
    return rows


def history(folder, model, matrix, ledger):
    """Verify old reports by identity. Older gates and grade labels cannot qualify a new build."""
    negative(ledger, 'published', 'qualification_granted')
    receipts = {}

    def verify_source(name, expected):
        require(Path(name).name == name and digest((folder/name).read_bytes()) == expected,
                'STALE_' + name)

    for kind in ('deployments', 'admission21', 'contract22'):
        for proof in ledger[kind]:
            for name, expected in proof['evidence'].items():
                verify_source(name, expected)
            if kind != 'contract22' or proof['model'] != model:
                continue
            tag = proof['window']
            checked = [g['complete'] for g in proof['gates']]
            require(len(checked) == 7 and all(checked) == proof['complete'], 'GATE_LIST')
            receipts[tag] = (proof['build'], proof['deployment'], sum(checked), None)
    for proof in ledger['roles24']:
        if proof['model'] != model:
            continue
        tag = proof['formal']
        negative(proof, 'real_elf', 'qualification_granted')
        require(tag not in receipts and proof['source'] == tag + '-gates.json', 'DUPLICATE_WINDOW')
        verify_source(proof['source'], proof['sha256'])
        require(len(proof['gates']) == 7 and
                sum(v == 'verified' for v in proof['gates'].values()) == proof['passed'], 'GATE_COUNT')
        receipts[tag] = (proof['artifact'], proof['deployment'], proof['passed'], set(proof['variants']))
    for item in matrix['roles24'] + matrix['contract22']:
        tag = item.get('formal', item.get('window'))
        artifact, deployment, _, _ = receipts[tag]
        require(artifact == item.get('artifact', item.get('build')) and item['deployment'] == deployment,
                'MIXED_HISTORY')
    return receipts


def attach_history(matrix, rows, receipts):
    counts = {}
    opened = set()
    complete = set()
    pending = []
    for original, row in zip(matrix['rows'], rows, strict=True):
        require(original['row'] == row['row'], 'ROW_ORDER')
        for entry in row['entries']:
            observations = [o for o in original['installed_closures'] if o['public'] == entry['name']]
            if not observations:
                continue
            details = []
            for obs in observations:
                tag = obs['window']
                artifact, deployment, passed, variants = receipts[tag]
                require(deployment == obs['deployment'] and (variants is None or obs['public'] in variants),
                        'OLD_WINDOW_SCOPE')
                details.append(dict(window=tag, gates_passed=passed, artifact=artifact, deployment=deployment,
                                    grade=obs['mechanism'], token_changed=obs['token_changed'],
                                    text_changed=obs['text_changed']))
            require(len({r['window'] for r in details}) == len(details), 'DUPLICATE_VARIANT')
            # Count each public name once, regardless of measurement or deployment repeats.
            grades = {r['grade'] for r in details}
            grade = next(iter(grades)) if len(grades)==1 else '分部署查看'
            counts[grade] = counts.get(grade, 0) + 1
            entry['prior_evidence'] = details
            opened.add(row['row'])
            if any(o['gates_passed']==7 for o in details):
                complete.add(row['row'])
            else:
                pending.append(dict(row=row['row'], public=entry['name']))
    return dict(historical_variant_grades=counts,
                rows_with_two_entry_evidence=sorted(opened), rows_with_any_seven_gate_window=sorted(complete),
                variants_without_seven_gate_window=pending,
                variants_with_a_seven_gate_window=sum(counts.values())-len(pending),
                candidate_pass_inferred=False)


def assemble(folder, evidence, version='dev43'):
    sources = {}

    def record(name):
        raw = (folder / (name + '.json')).read_bytes()
        sources[name+'.json'] = digest(raw)
        return json.loads(raw)

    build = record('build-' + version)
    wheel = build['sha256']
    install = record('install-' + version)
    cpu = record('cpu-' + version)
    cat = record('catalogue-' + version)
    for artifact in (build, install, cpu):
        negative(artifact, 'qualification_granted')
    require(build['clean_builds'] >= 2 and wheel == install['sha256'] == cpu['artifact'] == cat['build']
            and install['commit'] == build['commit'] and install['no_pythonpath'] and cpu['isolated'],
            'ARTIFACT')
    path = evidence / ('artifact-' + version) / build['wheel']
    require(digest(path.read_bytes()) == wheel, 'WHEEL')
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'WHEEL_DUPLICATE')
        files = {p: digest(z.read(p)) for p in z.namelist()}
    source_check(cat['installed_files'], files)
    active = {k: v for k, v in cat['public'].items() if v['status'] == 'development'}
    require(all(v['implementation'] == wheel and v['qualification_granted'] is False for v in active.values()),
            'CATALOGUE')
    recipes = {k: v['source'] for k, v in active.items()}
    visual = {k: recipes[k] for k, v in active.items() if v['semantic'].get('role') == 'image_patches'}
    images = record('visual-paths39')
    stacks = {}
    for stack in ('q2', 'q3', 'v2', 'v3'):
        proof = record('static-' + stack + '-' + version + '-a')
        stacks[stack] = inspect_static(proof, images[stack]['image'], wheel, recipes, files,
                                      stack.startswith('v'))
    require(len({r['image'] for r in stacks.values()}) == len(stacks), 'MIXED_IMAGES')
    for a, b in (('q2','q3'), ('v2','v3')):
        require(stacks[a]['config'] == stacks[b]['config'] and
                stacks[a].get('metadata') == stacks[b].get('metadata'), 'MIXED_CONFIG')
    cpu_scope = record('cpu-' + version + '-readonly')
    negative(cpu_scope, 'model_loaded', 'devices_used', 'plugin', 'control', 'qualification_granted')
    require(cpu_scope['wheel'] == wheel and cpu_scope['metadata']['metadata'] == stacks['v3']['metadata']
            and cpu_scope['metadata']['role_sha256'] == stacks['v3']['roles_sha256']
            and cpu_scope['metadata']['first'] == stacks['v3']['first_source'], 'CPU_REFERENCE')
    ledger = record('gates')
    models = {}
    for prefix, model in (('q', 'q4'), ('v', 'v41')):
        tag = prefix + 'vis' + version.removeprefix('dev')
        previous = prefix + 'vis42'
        old = record(previous + '-review')
        _, warnings = raw_window(evidence, previous, old)
        window, picks = read_window(evidence, tag, record(tag + '-review'), record(tag + '-repeat'),
                                    record(tag + '-decode-mapped'), build, stacks[prefix+'2']['image'],
                                    files, visual)
        matrix = record(model + '-41')
        rows = matrix_rows(matrix, active, picks, model)
        previous_gates = attach_history(matrix, rows, history(folder, model, matrix, ledger))
        group = cpu_scope['tests'][model]
        require(group['trials'] == 0 and group['repeated'] and group['fresh_identity']
                and group['returned_per_rank'] == len(recipes) and group['idle']
                and len(set(group['tp'])) == len(group['tp']) == cpu_scope['process_count']
                and len(group['ownership']) == len(group['tp']), 'CPU_SCOPE')
        models[model] = dict(rows=rows, window=tag, discovery=window, prior_gates=previous_gates,
                             cpu_projection=dict(members=group['tp'], ep=group['ep'], site=group['site'],
                                                 negatives=group['negatives'], loaded_model=False),
                             previous_warnings=warnings, historical=matrix['installed_summary'])
    return dict(artifact=wheel, commit=build['commit'], static=stacks, models=models, sources=sources,
                control_started=False, formal_closures_from_discovery=0, qualification_granted=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('records', type=Path)
    parser.add_argument('archives', type=Path)
    args = parser.parse_args()
    report = assemble(args.records, args.archives)
    (args.records / 'field-readiness43.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
        encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
