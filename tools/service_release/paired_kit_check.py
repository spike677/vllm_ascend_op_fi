"""Offline verification for the Qwen4 review archive. No service or grant operations."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


# This is an archive profile key, never a value of DCAT_DEDICATED_TASK.
DEFAULT_PROFILE = 'q4-default'
COMBINED = 'q4-combined'


def default_environment():
    return dict(DCAT_SERVICE_PROFILE='q4', DCAT_DEDICATED_DP='isolated-q4-2x2',
                DCAT_QSA_AXIS='acceptance', DCAT_EP_DETAIL='acceptance')


def protocol(task):
    return COMBINED if task == DEFAULT_PROFILE else task


def check_combination(task, rows):
    """An explicit legacy selector and an absent one share a wire tag, not a scope."""
    if protocol(task) != COMBINED:
        return
    required = {'saturation': 9}
    if task == DEFAULT_PROFILE:
        required.update(requant=11, previous=20)
    need(len(rows) == len(required) and
         {r['operation']['mode'] for r in rows} == set(required) and
         len({r['internal'] for r in rows}) == len({r['public'] for r in rows}) == len(rows)
         and all(r['task'] == COMBINED and r['target_filter'] == {}
                 and r['recovery'] == 'ONLINE_CHECK_REQUIRED'
                 and equal(r['rows'], [required[r['operation']['mode']]]) for r in rows),
         'COMBINED_PROFILE_SCOPE')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    out = {}
    for key, value in items:
        need(key not in out, 'DUPLICATE_FIELD')
        out[key] = value
    return out


def loads(raw):
    def reject(_):
        raise ValueError('NONFINITE_INPUT')
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(root):
    files = {}
    for line in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        value, name = line.split('  ', 1)
        need(name not in files and re.fullmatch('[0-9a-f]{64}', value), 'FILE_LIST')
        files[name] = value
    paths = list(root.rglob('*'))
    need(not any(p.is_symlink() for p in paths), 'SYMLINK')
    actual = {p.relative_to(root).as_posix(): digest(p) for p in paths if p.is_file()
              and p != root/'SHA256SUMS'}
    need(files == actual, 'PACKAGE_BYTES')
    kit = loads((root/'index.json').read_bytes())
    need(kit['scope'] == 'offline_review_only' and kit['authorization'] is None and
         kit['qualification_granted'] is False and kit['field_elf_proven'] is False and
         files['q4-validation.pyz'] == kit['client'] and files[kit['wheel_name']] == kit['wheel'],
         'PACKAGE_SCOPE')
    return kit


def equal(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def check_row(task, row, claim):
    # A receipt from another profile, selector or recovery policy is never interchangeable.
    need(protocol(task) == row['task'] == claim['task'], 'TASK')
    for part in ('public', 'internal', 'alias', 'rows', 'operation', 'target_filter',
                 'recovery', 'registry', 'dcat'):
        need(equal(row[part], claim[part]), 'DRIFT_' + part.upper())
    need(claim['field_authority'] is None and claim['actual_84'] is None, 'NO_GRANT')


@contextmanager
def export_environment(task, template):
    if task == DEFAULT_PROFILE:
        # Even an empty inherited task changes product selection. Do not
        # unset it on the caller's behalf or infer a local fallback.
        need(equal(template, default_environment()) and
             not any(k.startswith('DCAT_') for k in os.environ), 'DIRTY_TASK')
    else:
        need(set(template) <= {'DCAT_SERVICE_PROFILE', 'DCAT_DEDICATED_DP', 'DCAT_DEDICATED_TASK',
                           'DCAT_DP_WEIGHT_LAYERS', 'DCAT_DEDICATED_RECOVERY',
                           'DCAT_QSA_AXIS', 'DCAT_EP_DETAIL'} and
         ('DCAT_EP_DETAIL' not in template or
          (task.startswith('q4-ep-') and template['DCAT_EP_DETAIL'] == 'acceptance')) and
         ('DCAT_QSA_AXIS' not in template or
          (task == 'q4-dp-queries' and template['DCAT_QSA_AXIS'] == 'acceptance')) and
         template['DCAT_SERVICE_PROFILE'] == 'q4' and template['DCAT_DEDICATED_DP'] == 'isolated-q4-2x2'
         and template.get('DCAT_DEDICATED_TASK') == task and all(k not in os.environ for k in template),
         'DIRTY_TASK')
    try:
        # Only this short-lived, isolated process gets the offline export parameters.
        os.environ.update(template)
        yield
    finally:
        for key in template:
            os.environ.pop(key, None)


def exported_profile(root, task, template, sysinfo):
    from tools.service_validation import paired_accept
    with export_environment(task, template):
        rows, summary = paired_accept.selected(root/'exports'/task, sysinfo['sha256'], sysinfo['version'])
    check_combination(task, rows)
    if task == DEFAULT_PROFILE:
        summary = dict(summary, profile_key=task, task_selector=None)
    return rows, summary


def check_export(root, kit, task, sysinfo):
    entry = kit['tasks'][task]
    rows, summary = exported_profile(root, task, entry['environment'], sysinfo)
    need(equal(summary, entry['check']) and len(rows) == len(entry['records']), 'EXPORT_RECEIPT')
    for row, claim in zip(rows, entry['records'], strict=True):
        check_row(task, row, claim)
    return summary


def reviewed_options(argv, known):
    """Bound the option vocabulary before invoking vLLM. Never load arbitrary config files."""
    need(type(argv) is list and len(argv) >= 3 and all(type(a) is str and '\x00' not in a for a in argv)
         and argv[:2] == ['vllm', 'serve'], 'SERVE_ARGV')
    need(argv[2].startswith('/') and '..' not in argv[2].split('/') and argv[2] != '/', 'MODEL_PATH')
    flags = {'--trust-remote-code', '--enable-prefix-caching', '--enable-expert-parallel',
             '--enforce-eager', '--enable-auto-tool-choice'}
    ints = {'--port', '--api-server-count', '--max-num-seqs', '--max-model-len',
            '--max-num-batched-tokens', '--data-parallel-size', '--tensor-parallel-size',
            '--data-parallel-size-local'}
    values = {}
    i = 3
    while i < len(argv):
        name, sep, value = argv[i].partition('=')
        i += 1
        need(name in known, 'UNREVIEWED_OPTION')
        need(name not in values or name == '--middleware', 'DUPLICATE_OPTION')
        if name in flags:
            need(not sep, 'FLAG_VALUE')
            value = True
        elif not sep:
            need(i < len(argv) and not argv[i].startswith('-'), 'MISSING_VALUE')
            value = argv[i]
            i += 1
        if name in ints:
            need(re.fullmatch('[0-9]{1,12}', value), 'INTEGER_ARGUMENT')
            value = int(value)
        elif name == '--gpu-memory-utilization':
            need(re.fullmatch(r'[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?', value), 'MEMORY_ARGUMENT')
            value = float(value)
            need(0 < value <= 1, 'MEMORY_ARGUMENT')
        elif name == '--additional-config':
            value = loads(value)
            need(type(value) is dict, 'ADDITIONAL_CONFIG')
        if name == '--middleware':
            values.setdefault(name, []).append(value)
        else:
            values[name] = value
    return values


def expected_config(argv, reference):
    """Offline comparison only. The live roster path always requires native parsing as well."""
    known = {a for a in reference['argv'][3:] if a.startswith('--')}
    expected = reviewed_options(reference['argv'], known)
    given = reviewed_options(argv, known)
    need(set(given) == set(expected), 'INCOMPLETE_REFERENCE')
    port = given['--port']
    need(0 < port < 65536 and port not in (8181, 8182), 'PRIVATE_PORT')
    need(not set(given['--additional-config']).difference(expected['--additional-config']),
         'UNREVIEWED_ADDITIONAL_CONFIG')
    expected['--port'] = port
    for key, required in expected.items():
        need(equal(given[key], required), 'CHANGED_' + key[2:].upper().replace('-', '_'))
    return dict(reference['config'], port=port)


def native_config(argv, reference):
    """Same parser, effective-config guard and stack validation as the sealed collector."""
    expected = expected_config(argv, reference)
    try:
        from tools.service_validation import paired_accept, paired_q4
        options, cfg = paired_accept.launch(argv.copy())
        actual = paired_q4.configuration(options, cfg)
    except ModuleNotFoundError as exc:
        raise ValueError('TARGET_STACK_REQUIRED') from exc
    except SystemExit as exc:
        raise ValueError('NATIVE_PARSE_REJECTED') from exc
    for k, value in expected.items():
        # A default left unresolved by the parser is rechecked from the Worker census.
        if value is not None:
            need(equal(actual[k], value), 'NATIVE_CONFIG_DRIFT')
    return actual


def native_plugins():
    """Only load framework entry points in this detached parser, never product plugins."""
    from importlib import metadata
    entries = [ep for d in metadata.distributions() for ep in d.entry_points
               if ep.group.startswith('vllm.')]
    framework = {ep.name for ep in entries if ep.module.split('.', 1)[0] in ('vllm','vllm_ascend')}
    other = {ep.name for ep in entries if ep.module.split('.', 1)[0] not in ('vllm','vllm_ascend')}
    allowed = framework - other - {'dcatpfi_service'}
    declared = os.environ.get('VLLM_PLUGINS', '')
    if declared:
        need(set(declared.split(',')) <= allowed, 'UNREVIEWED_PLUGIN')
    else:
        os.environ['VLLM_PLUGINS'] = ','.join(sorted(allowed)) or '__no_vllm_plugins__'
    return os.environ['VLLM_PLUGINS'].split(',')


def census(view, task, *, run, installed, expected, records):
    from tools.service_validation.paired_q4 import startup
    from fault_injection.b3.service_snapshot_ownership import Owners
    from dcatpfi_tools.service_dedicated import STACK
    need(type(run) is str and re.fullmatch('[0-9a-f]{32}', run), 'RUN_ID')
    report = startup([view], run=run, installed=installed, expected=expected)
    owners = Owners.bind(report, view['identity'])
    # Old archives contain only fingerprints. Report unknown provenance
    # separately from validated membership and from live control evidence.
    sources = view.get('scheduler_sources')
    if sources is None:
        sources = {}
    need(type(sources) is dict and all(v is None or type(v) is str and re.fullmatch('[0-9a-f]{64}', v)
                                       for v in sources.values()), 'SCHEDULER_SOURCE_RECORD')
    changed = [name for name, digest in STACK.items() if sources.get(name) != digest]
    check_combination(task, records)
    names = {r['internal'] for r in records}
    need(names and all(r['task'] == protocol(task) for r in records) and
         all(set(row['sites']) == names for row in view['sites']), 'TASK_NAMES')
    # A successful startup merge proves a roster only. Report missing sites individually.
    candidates = {}
    for rec in records:
        items = [s['sites'][rec['internal']] for s in view['sites']]
        candidates[rec['public']] = [
            dict(rank=rank, reason=detail.get('reason'), has_witness=bool(detail.get('witness')))
            for rank, detail in zip(owners.members, items, strict=True)]
    return dict(task=task, api_count=report['api_count'], tp=owners.tp, ep=owners.ep,
                dp=[x['replica']['dp'] for x in view['identity']], members=owners.members,
                boots=owners.boots, prefix=report['prefix'], async_scheduling=report['async_scheduling'],
                capacity=expected['capacity'], candidates=candidates, run=run,
                scheduler_unverified=changed, scheduler_protocol=view.get('scheduler_protocol'),
                versions_by_rank={str(x['rank']):x['versions'] for x in view['identity']},
                observation='saved_startup_roster_only', live_identity_checked=False,
                consumption_proven=False, recovery_proven=False)


def run(args):
    root = Path(__file__).resolve().parent
    kit = inventory(root)
    fields = {'run', 'task', 'startup', 'serve_argv'}
    allowed = {'config': {'task', 'serve_argv'}, 'compare': {'serve_argv'}, 'census': fields}
    need({k for k in fields if getattr(args,k) is not None} == allowed.get(args.action, set()), 'OPTIONS')
    out = dict(action=args.action, control_enabled=False, qualification_granted=False,
               field_elf_proven=False, checksums=digest(root/'SHA256SUMS'), wheel=kit['wheel'])
    if args.action == 'inventory':
        return out
    if args.serve_argv:
        params = args.serve_argv.read_bytes()
        args.raw_digest = out['argv_sha256'] = sha256(params).hexdigest()
        argv = loads(params)
        out.update(native_parsed=False, reference_argv_sha256=digest(root/'reference-argv.json'),
                   matched_reference_tokens=equal(argv, kit['reference']['argv']))
        if args.action == 'compare':
            out.update(expected=expected_config(argv, kit['reference']),
                       observation='reviewed_values_only', requires_native_check=True)
            return out
    need(sys.flags.isolated and not os.environ.get('PYTHONPATH') and not any(
        k.startswith('DCAT_') and v for k, v in os.environ.items()), 'OFFLINE_CLEAN_ENV')
    if args.serve_argv:
        out['parser_plugins'] = native_plugins()
    sys.path.insert(0, str(root/'q4-validation.pyz'))
    try:
        import torch  # Check the existing stack. Do not install or load new backends here.
    except (OSError, ImportError) as exc:
        raise ValueError('TORCH_RUNTIME_REQUIRED') from exc
    from dcatpfi_tools.service_install import installed_files
    info = installed_files()
    need(info['sha256'] == kit['implementation'], 'INSTALLED_PRODUCT')
    tasks = kit['tasks']
    if args.action in ('config', 'census'):
        need(args.task in tasks, 'TASK')
        tasks = [args.task]
    out['profiles'] = {task: check_export(root, kit, task, info) for task in tasks}
    if args.serve_argv:
        template = kit['tasks'][args.task]['environment']
        with export_environment(args.task, template):
            expected = native_config(argv, kit['reference'])
            out.update(argv=argv, native_parsed=True, effective=expected, observation='native_parse_only')
    if args.action == 'census':
        raw = args.startup.read_bytes()
        out['startup_sha256'] = sha256(raw).hexdigest()
        out['census'] = census(loads(raw), args.task, run=args.run, installed=info['sha256'],
                               expected=expected,
                               records=kit['tasks'][args.task]['records'])
    return out


def main(output):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('action', choices=('inventory', 'check', 'compare', 'config', 'census'))
    p.add_argument('--task')
    p.add_argument('--run')
    p.add_argument('--startup', type=Path)
    p.add_argument('--serve-argv', type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(run(args), sort_keys=True, allow_nan=False), file=output)
    except Exception as exc:
        msg = str(exc)
        reason = msg if re.fullmatch('[A-Z0-9_]{3,80}', msg) else type(exc).__name__
        step = {'TORCH_RUNTIME_REQUIRED': 'check_torch_and_its_native_runtime',
                'TARGET_STACK_REQUIRED': 'check_in_target_image_without_starting_service',
                'NATIVE_PARSE_REJECTED': 'check_target_parser_and_original_argv',
                'TASK_NAMES': 'compare_declared_task_with_all_four_startup_records',
                'PACKAGE_BYTES': 'recheck_zip_hash_and_unpack_in_new_directory'}
        classification = ('unreviewed' if reason.startswith(('UNREVIEWED_', 'INCOMPLETE_', 'TARGET_STACK_'))
                          else 'different' if reason.startswith(('CHANGED_', 'PRIVATE_PORT', 'NATIVE_CONFIG_'))
                          else 'rejected')
        print(json.dumps(dict(failed=True, action=args.action, reason=reason,
                              argv_sha256=getattr(args,'raw_digest',None), classification=classification,
                              control_enabled=False, qualification_granted=False,
                              next_step=step.get(reason, 'verify_artifacts_and_original_startup'))), file=output)
        return 1
    return 0


if __name__ == '__main__':
    # vLLM and driver libraries may print from C at shutdown. Reserve the original
    # output solely for the JSON response until this standalone process exits.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8') as report:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.exit(main(report))
