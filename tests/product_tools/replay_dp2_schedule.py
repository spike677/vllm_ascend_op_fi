"""Reconcile archived framework counterexamples with installed row-38 CPU arithmetic."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/service_validation'))

from collective_members import compare_samples
from replica_routes import check


MANIFEST = 'f5b2013f331f564d5a6c378476eaf18a590785e71aef2e642da41c2101084e88'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_archive(side):
    manifest = side/'SHA256SUMS'
    check(sha(manifest) == MANIFEST, 'MANIFEST')
    files = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        p = side/name
        check(name not in files and p.resolve().parent == side.resolve()
              and not p.is_symlink() and digest == sha(p), 'SIDECAR')
        files[name] = digest
    check(len(files) == 17, 'ARCHIVE_COUNT')
    return {Path(k).stem: read(side/k) for k in files if k.endswith('.json')}


def schedule(key, record, partial):
    q = key.startswith('q')
    votes = record['table']
    expected = set(itertools.product((False, True), repeat=4))
    for row in votes:
        work, pause = row['work'], row['pause']
        key4 = (*work, *pause)
        check(len(work) == len(pause) == 2 and all(type(v) is bool for v in key4)
              and key4 in expected, 'VOTE_INPUT')
        expected.remove(key4)
        check(row['agreed'] is all(pause) and row['keep_running'] is
              (any(work) or pause[0] != pause[1]), 'VOTE')
    check(not expected and record['partial']['pause_returned'] is False
          and record['partial']['pending'] is True and record['partial']['paused'] is True,
          'PARTIAL_PAUSE')
    waiting = [r for r in record['queues'] if r['where'] in ('waiting', 'async_kv_waiting')]
    check(len(waiting) == 1 + int(q) and all(r['counts'] == [0, 1] and r['has_work'] is False
          and r['pause_returned'] is True and r['new_requests_rejected'] is q for r in waiting),
          'QUEUED_WORK')
    cases = {r['case']: r for r in record['resume']}
    check(len(cases) == len(record['resume']) == 6 and cases['pending']['error'] == 'RuntimeError'
          and not cases['pending']['entered_max'] and not cases['active']['entered_max']
          and not cases['agreed']['running'] and cases['remote_waiting']['running'] is True
          and bool(cases['idle']['entered_max']) is not q, 'RESUME_CASES')
    late = cases['max_timeout']
    check(late['error'] == 'TimeoutError' and late['paused'] is False
          and late['entered_max'] == [[0, False]], 'MAX_TIMEOUT')
    histories = partial['results']
    check(len(histories) == 2 and {h[-1][0] for h in histories} == {0, 1}
          and all(h[:3] == [[0, 'submit'], [1, 'submit'], ['api', 'saw failure']]
                  and len(h) == 4 and h[-1][1] == 'late completion' for h in histories),
          'LATE_RPC')
    return dict(votes=len(votes), scenarios=len(cases), late_replies=len(histories),
                incomplete_pause=record['partial'], max_timeout=late, idle=cases['idle'],
                waiting=waiting, owner_proven=False, online_transition_proven=False)


def audit(side, sources, reports, wheel, installed):
    db = check_archive(side)
    check(db['diagnostics']['device'] is False, 'CPU_ONLY')
    result = {}
    for key in ('q2', 'q3', 'v2', 'v3'):
        inventory = db['inventory'][key]
        boundary = db['boundary'][key]
        t = db['transport']['stacks'][key]
        partial = db['partial'][key]
        identity = read(reports/'comm38-paths.json')[key]
        check(all(x['archive'] == identity['archive'] and x['image'] == identity['image']
                  for x in (inventory, boundary, t)) and partial['image'] == identity['image']
              and inventory['error'] == [], 'STACK')
        hashes = {}
        for path in ('vllm/v1/engine/core.py', 'vllm/v1/engine/core_client.py',
                     'vllm/v1/engine/async_llm.py', 'vllm/config/parallel.py'):
            hashes[path] = sha(sources/key/path)
            check(hashes[path] == boundary['source'][path]['sha'], 'SCHEDULER_HASH')
        check(partial['file'] == hashes['vllm/v1/engine/core_client.py'], 'CLIENT_HASH')
        file = reports/f'comm38-abi-{key}.json'
        check(t['abi_file'] == sha(file) and t['lib'] == read(file)['libraries']
              and t['real_collective'] is False and not t['matching_translation_units'],
              'ABI_SCOPE')
        calls = t['py_test']['calls']
        check(calls == [[1, 2, 256, 'bf16', 'SUM', 8, 40]]
              and t['py_test']['returned'] == 2, 'SEPARATE_RECEIVE')
        group_width = 2 if key.startswith('q') else 8
        groups = tuple(tuple(range(i*group_width, (i+1)*group_width)) for i in range(2))
        samples = db['diagnostics']['probe'][key]
        checks = compare_samples(groups, samples)
        check(all(x['different_words'] == sample['different_words']
                  and sample['wire_order_observable_from_sum'] is False
                  for x, sample in zip(checks, samples)), 'MUTATION_COUNTS')
        header = 'torch_npu/include/torch_npu/csrc/distributed/HcclCompile.h'
        result[key] = dict(archive=identity['archive'], image=identity['image'], files=hashes,
                           scheduler=schedule(key, boundary, partial), members=checks,
                           abi=t['abi_file'], cached_header=t['source'][header]['sha'],
                           cpp_chain_complete=False, py_uses_separate_result=True)
    reviewed = db['revision']['dev50']
    check(reviewed['wheel'] == sha(wheel) == read(reports/'build-dev50.json')['sha256'], 'WHEEL')
    modules = {}
    with zipfile.ZipFile(wheel) as z:
        for name, mod in list(sys.modules.items()):
            if name.split('.')[0] in ('fault_injection','dcatpfi_tools') and getattr(mod,'__file__',None):
                p = Path(mod.__file__).resolve()
                source = p.relative_to(installed.resolve()).as_posix()
                check(p.read_bytes() == z.read(source), 'INSTALLED_' + source)
                modules[source] = sha(p)
    check('fault_injection/engines/collective_quant_error.py' in modules
          and 'fault_injection/b3/collective_reference.py' in modules, 'REFERENCE')
    return dict(manifest=MANIFEST, verified_inputs=17, stacks=result, installed=modules,
                build=reviewed, devices_used=False, qualification_granted=False, control=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('side', 'sources', 'reports', 'wheel', 'installed', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    opts = parser.parse_args()
    output = audit(opts.side, opts.sources, opts.reports, opts.wheel, opts.installed)
    opts.output.write_bytes((json.dumps(output, sort_keys=True, indent=2)+'\n').encode())
