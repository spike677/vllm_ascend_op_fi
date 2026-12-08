"""Download sealed originals and independently review a closed ca65 window.

No NPU operations, retry, source modification, or qualification migration.
Only a complete independently reconstructed PASS updates the regression count.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import shlex
import subprocess
import sys
import tarfile

REPO = pathlib.Path(__file__).resolve().parents[1]
DOCS = REPO / 'docs/v1.1-20261206/entry-audit-20261207'
EVIDENCE = REPO / '.codex-tmp/contracts-evidence'
CANDIDATE = REPO / '.codex-tmp/contracts-candidates/ca65'
REMOTE = '/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207'
SHA = '92ee8198d83f3396c7519fe337ac2a2c2e8c5dfe45bac666cab7cd9ff6029b6c'
REVIEWERS = dict(R1='ca65_r1', R2='contract_parameter', logits='contract_logits',
    vision='contract_vision', rope='contract_rope', sampling='contract_sampling',
    collective='contract_collective', attention='contract_attention', kv='contract_kv',
    pre_rope='contract_kv', native_hccl='contract_native_collective',
    native26='contract_native_row26', native20='contract_native_input', native41='contract_native_tail')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def command(args, timeout=180):
    result = subprocess.run(args, cwd=REPO, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace') + result.stdout.decode(errors='replace'))
    return result.stdout.decode('utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=REVIEWERS)
    parser.add_argument('window')
    args = parser.parse_args()
    assert re.fullmatch(r'ca65-regression-[a-z0-9-]+', args.window)
    # Archive only after the bounded executor has closed and sealed the window.
    code = '''import hashlib,json,pathlib,tarfile
p=pathlib.Path(@REMOTE@);w=p/@WINDOW@
s=json.loads((w/'state.json').read_bytes());b=json.loads((w/'bounded-result.json').read_bytes())
assert s['window_closed'] and not s['fault_active'] and s['status']=='PASSED'
assert not s.get('failed_items') and not s.get('recovery_required')
assert s['source_manifest_sha256']==@SHA@ and b['exit_code']==0
a=p/(@WINDOW@+'-originals.tar.gz')
if not a.exists():
 part=a.with_suffix(a.suffix+'.part')
 assert not part.exists(),'ARCHIVE_STILL_BEING_WRITTEN'
 with tarfile.open(part,'w:gz',compresslevel=1) as t:t.add(w,arcname=w.name)
 part.rename(a)
print(json.dumps(dict(path=str(a),bytes=a.stat().st_size,sha256=hashlib.sha256(a.read_bytes()).hexdigest(),raw_manifest_sha256=hashlib.sha256((w/'SHA256SUMS.json').read_bytes()).hexdigest())))
'''.replace('@REMOTE@', repr(REMOTE)).replace('@WINDOW@', repr(args.window)).replace('@SHA@', repr(SHA))
    meta = json.loads(command(['ssh', 'npu-dual', 'python3 -c ' + shlex.quote(code)], timeout=600))
    archive = EVIDENCE / (args.window + '-originals.tar.gz')
    if not archive.exists() or sha(archive) != meta['sha256']:
        command(['scp', 'npu-dual:' + meta['path'], str(archive)], timeout=600)
    assert sha(archive) == meta['sha256'] and archive.stat().st_size == meta['bytes']
    print(json.dumps(dict(stage='ARCHIVE_SHA_VERIFIED', bytes=meta['bytes'], sha256=meta['sha256'])), flush=True)
    # Keep evidence byte-for-byte intact while staying below Windows MAX_PATH.
    extracted = REPO / '.codex-tmp/r65' / args.group.lower()
    extracted.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package:
        for member in package.getmembers():
            assert not member.issym() and not member.islnk()
            assert (extracted / member.name).resolve().is_relative_to(extracted.resolve())
        package.extractall(extracted, filter='data')
    root = extracted / args.window
    assert sha(root / 'SHA256SUMS.json') == meta['raw_manifest_sha256']
    print(json.dumps(dict(stage='EXTRACTED', root=str(root))), flush=True)
    review_path = DOCS / ('ca65-regression-' + args.group.lower() + '-independent-review.json')
    review_args = [str(root), str(review_path), str(CANDIDATE / 'extracted/source'),
                   str(CANDIDATE / 'source-manifest.json')]
    if args.group not in ('R1', 'R2', 'logits'):
        review_args.append(str(EVIDENCE / 'demoncatpfi-0.4.0rc8-py3-none-any.whl'))
    if args.group == 'rope':
        review_args.append(str(EVIDENCE / 'ca28-tokenize-original.json'))
    if args.group == 'pre_rope':
        review_args.append('--pre-rope')
    module = 'tools.review_' + REVIEWERS[args.group] + '_window'
    bootstrap = "import os,runpy,sys;h=os.add_dll_directory(r'C:\\Users\\admin\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\native\\jxrlib\\jxrlib\\bin');sys.argv=[" + repr(module) + "]+sys.argv[1:];runpy.run_module(" + repr(module) + ",run_name='__main__')"
    print(command([sys.executable, '-X', 'utf8', '-c', bootstrap, *review_args], timeout=1800), flush=True)
    review = read(review_path)
    assert review['status'] == 'PASSED' and review['source_manifest_sha256'] == SHA
    scope = read(DOCS / 'ca65-regression-scope-check.json')['groups']
    expected = (scope['module'] + scope['quant'] if args.group == 'R1' else
                scope['parameter'] if args.group == 'R2' else scope[args.group])
    assert set(review['results']) == set(expected)
    assert all(v['status'] == 'PASSED' for v in review['results'].values())
    originals = read(root / 'c22-originals.json')
    for name in expected:
        folder = root / 'items' / name.replace('.', '_')
        requests = originals[name]['requests']
        for phase in ('baseline', 'fault', 'restored'):
            # Fault request zero was executed inside formal inject and its
            # output/proof is checked by the group reviewer; never replay it.
            for index in range(1 if phase == 'fault' else 0, len(requests)):
                body = read(folder / phase / (str(index) + '.request.json'))
                body.pop('request_id')
                assert body == requests[index], ('REQUEST_ORDER_OR_PARAMETERS_CHANGED', name, phase, index)
    review['external_request_order_and_parameters_equal_to_c22'] = True
    review['review_orchestrator_sha256'] = sha(pathlib.Path(__file__))
    write(review_path, review)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt = dict(group=args.group, window=args.window, candidate='ca65',
        source_manifest_sha256=SHA, status='INDEPENDENTLY_PASSED', names=expected,
        seconds=review['seconds'], review=review_path.name, review_sha256=sha(review_path),
        archive=meta, reviewed_at=now, qualification_granted=False)
    write(DOCS / ('ca65-regression-' + args.group.lower() + '-receipt.json'), receipt)
    progress = read(DOCS / 'a2-ca65-progress.json')
    for row in progress['rows']:
        name = row['public_name']
        if name in review['results']:
            row.setdefault('historical_result', row.get('result'))
            row.update(status='A2_FAULT_RECOVERY_INDEPENDENTLY_PASSED', evidence=review_path.name, result=review['results'][name],
                single_candidate_status='INDEPENDENTLY_PASSED', single_candidate='ca65',
                source_manifest_sha256=SHA, raw_window=args.window,
                raw_manifest_sha256=meta['raw_manifest_sha256'])
    passed = sum(r.get('single_candidate_status') == 'INDEPENDENTLY_PASSED' for r in progress['rows'])
    progress.update(updated_at=now, current_open_names=0, current_window=None, cumulative_fault_recovery=passed)
    progress['single_candidate'].update(passed=passed)
    write(DOCS / 'a2-ca65-progress.json', progress)
    state = read(DOCS / 'implementation-state.json')
    state.update(updated_at=now, status='CA65_SINGLE_CANDIDATE_REGRESSION_' + args.group + '_INDEPENDENTLY_PASSED')
    regression = state['ca65_regression']
    regression['windows'] = [r for r in regression['windows'] if r['group'] != args.group] + [receipt]
    regression.update(passed=passed, status=args.group + '_INDEPENDENTLY_PASSED')
    state['current_window'].update(closed=True, status='INDEPENDENTLY_PASSED',
        independent_review_pending=False, open_names=0, fault_active=False)
    state['reporting_counts'].update(current_deployment=None, current_deployment_open_names=0,
                                     current_deployment_bound_contracts=0)
    write(DOCS / 'implementation-state.json', state)
    summary = DOCS / 'a2-ca65-current-summary.md'
    marker = '\n### 已独立复核的 ca65 窗口\n'
    rows = [marker, f'\n截至 {now}：历史累计 **61/65**；单一 ca65 **{passed}/61**。'
            '下表均为新进程、新绑定、新原件；当前部署状态以 implementation-state.json 为准。\n',
            '\n|窗口|通过名字数|失败|窗口秒数|独立复核|\n|---|---:|---:|---:|---|\n']
    for entry in regression['windows']:
        rows.append(f"|{entry['group']}|{len(entry['names'])}|0|{entry['seconds']:.2f}|[{entry['review']}]({entry['review']})|\n")
    summary.write_text(summary.read_text(encoding='utf-8').split(marker)[0] + ''.join(rows), encoding='utf-8')
    print(json.dumps(dict(window=args.window, reviewed_names=len(expected), single_ca65=f'{passed}/61',
                         historical='61/65', current_open='0/65', receipt=receipt), ensure_ascii=False))


if __name__ == '__main__':
    main()
