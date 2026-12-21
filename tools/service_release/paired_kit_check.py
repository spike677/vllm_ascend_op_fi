"""Offline verification for the Qwen4 review archive. No service or grant operations."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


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
    need(task == row['task'] == claim['task'], 'TASK')
    for part in ('public', 'internal', 'alias', 'rows', 'operation', 'target_filter',
                 'recovery', 'registry', 'dcat'):
        need(equal(row[part], claim[part]), 'DRIFT_' + part.upper())
    need(claim['field_authority'] is None and claim['actual_84'] is None, 'NO_GRANT')


def check_export(root, kit, task, sysinfo):
    from tools.service_validation import paired_accept
    entry = kit['tasks'][task]
    template = entry['environment']
    need(set(template) <= {'DCAT_SERVICE_PROFILE', 'DCAT_DEDICATED_DP', 'DCAT_DEDICATED_TASK',
                           'DCAT_DP_WEIGHT_LAYERS', 'DCAT_DEDICATED_RECOVERY'} and
         template['DCAT_SERVICE_PROFILE'] == 'q4' and template['DCAT_DEDICATED_DP'] == 'isolated-q4-2x2'
         and template['DCAT_DEDICATED_TASK'] == task and all(k not in os.environ for k in template),
         'DIRTY_TASK')
    try:
        # Only this short-lived, isolated process gets the offline export parameters.
        os.environ.update(template)
        rows, summary = paired_accept.selected(root/'exports'/task, sysinfo['sha256'], sysinfo['version'])
    finally:
        for key in template:
            os.environ.pop(key, None)
    need(equal(summary, entry['check']) and len(rows) == len(entry['records']), 'EXPORT_RECEIPT')
    for row, claim in zip(rows, entry['records'], strict=True):
        check_row(task, row, claim)
    return summary


def expected_config(argv, reference):
    # Exact, previously parsed reference arguments apart from the two instance inputs.
    need(type(argv) is list and all(type(a) is str for a in argv), 'SERVE_ARGV')
    wanted = reference['argv'].copy()
    need(len(wanted) == len(argv) and argv[2].startswith('/') and '..' not in argv[2].split('/')
         and argv[2] not in ('/', ''), 'MODEL_PATH')
    pos = wanted.index('--port') + 1
    need(re.fullmatch('[1-9][0-9]{0,4}', argv[pos]) and int(argv[pos]) < 65536 and
         int(argv[pos]) not in (8181, 8182), 'PRIVATE_PORT')
    wanted[2], wanted[pos] = argv[2], argv[pos]
    need(argv == wanted, 'REFERENCE_ARGUMENTS')
    return dict(reference['config'], port=int(argv[pos]))


def census(view, task, *, run, installed, expected, records):
    from tools.service_validation.paired_q4 import startup
    from fault_injection.b3.service_snapshot_ownership import Owners
    from dcatpfi_tools.service_dedicated import STACK
    need(type(run) is str and re.fullmatch('[0-9a-f]{32}', run), 'RUN_ID')
    report = startup([view], run=run, installed=installed, expected=expected)
    owners = Owners.bind(report, view['identity'])
    need(view['scheduler_sources'] == STACK, 'SCHEDULER_SOURCE')
    names = {r['internal'] for r in records}
    need(names and all(r['task'] == task for r in records) and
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
                observation='saved_startup_roster_only', live_identity_checked=False,
                consumption_proven=False, recovery_proven=False)


def run(args):
    root = Path(__file__).resolve().parent
    kit = inventory(root)
    fields = (args.run, args.task, args.startup, args.serve_argv)
    need(all(fields) if args.action == 'census' else all(x is None for x in fields), 'OPTIONS')
    out = dict(action=args.action, control_enabled=False, qualification_granted=False,
               field_elf_proven=False, checksums=digest(root/'SHA256SUMS'), wheel=kit['wheel'])
    if args.action == 'inventory':
        return out
    need(sys.flags.isolated and not os.environ.get('PYTHONPATH') and not any(
        k.startswith('DCAT_') and v for k, v in os.environ.items()), 'OFFLINE_CLEAN_ENV')
    sys.path.insert(0, str(root/'q4-validation.pyz'))
    try:
        import torch  # Check the existing stack. Do not install or load new backends here.
    except (OSError, ImportError) as exc:
        raise ValueError('TORCH_RUNTIME_REQUIRED') from exc
    from dcatpfi_tools.service_install import installed_files
    info = installed_files()
    need(info['sha256'] == kit['implementation'], 'INSTALLED_PRODUCT')
    tasks = kit['tasks']
    if args.action == 'census':
        need(args.task in tasks, 'TASK')
        tasks = [args.task]
    out['profiles'] = {task: check_export(root, kit, task, info) for task in tasks}
    if args.action == 'census':
        raw, params = args.startup.read_bytes(), args.serve_argv.read_bytes()
        out['startup_sha256'] = sha256(raw).hexdigest()
        out['argv_sha256'] = sha256(params).hexdigest()
        out['census'] = census(loads(raw), args.task, run=args.run, installed=info['sha256'],
                               expected=expected_config(loads(params), kit['reference']),
                               records=kit['tasks'][args.task]['records'])
    return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('action', choices=('inventory', 'check', 'census'))
    p.add_argument('--task')
    p.add_argument('--run')
    p.add_argument('--startup', type=Path)
    p.add_argument('--serve-argv', type=Path)
    try:
        print(json.dumps(run(p.parse_args()), sort_keys=True, allow_nan=False))
    except Exception as exc:
        msg = str(exc)
        reason = msg if re.fullmatch('[A-Z0-9_]{3,80}', msg) else type(exc).__name__
        step = {'TORCH_RUNTIME_REQUIRED': 'check_torch_and_its_native_runtime',
                'REFERENCE_ARGUMENTS': 'review_private_serve_argv_preserve_business_config',
                'TASK_NAMES': 'compare_declared_task_with_all_four_startup_records',
                'PACKAGE_BYTES': 'recheck_zip_hash_and_unpack_in_new_directory'}
        print(json.dumps(dict(failed=True, reason=reason, control_enabled=False,
                              qualification_granted=False, next_step=step.get(reason, 'verify_artifacts_and_original_startup'))))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
