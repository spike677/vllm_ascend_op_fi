"""Review sealed pre-write refusal evidence; never grants a binding."""
import hashlib
import json
import pathlib
import sys


ZERO = ('active_hooks', 'kv_leases', 'method_pins', 'snapshots',
        'native_regions', 'hccl_state', 'hccl_buffer_bytes', 'pending')
CASES = ('missing-contracts', 'one-rank-stale-boot', 'malformed-name')


def check_zero(rows):
    if sorted(r['rank'] for r in rows) != [0, 1]:
        raise ValueError('RANK_SET')
    for row in rows:
        audit = row.get('audit', row.get('value', {}).get('audit', row.get('value', {})))
        if audit['owner'] is not None or audit['recovery_required'] or any(audit[k] != 0 for k in ZERO):
            raise ValueError('AUDIT_NOT_ZERO')


def review(root):
    root = pathlib.Path(root).resolve()
    manifests = json.loads((root / 'SHA256SUMS.json').read_bytes())
    actual = {p.name for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'}
    if set(manifests) != actual:
        raise ValueError('EVIDENCE_MANIFEST_FILE_SET')
    for name, digest in manifests.items():
        target = (root / name).resolve()
        if not target.is_relative_to(root) or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError('EVIDENCE_FILE_SHA:' + name)
    read = lambda name: json.loads((root / name).read_bytes())
    state = read('state.json')
    if state['status'] != 'PASSED' or not state['window_closed'] or not state['isolation_removed']:
        raise ValueError('WINDOW_NOT_PASSED_AND_CLOSED')
    bootstrap = read('bootstrap.json')
    if bootstrap['exit_code'] != 0 or sorted(r['rank'] for r in bootstrap['ranks']) != [0, 1]:
        raise ValueError('BOOTSTRAP_RANK_SET')
    for row in bootstrap['ranks']:
        value = row['value']
        if len(value['recipes']) != 67 or value['shared_contracts']['bound_contracts'] != 0:
            raise ValueError('BOOTSTRAP_EXPECTED_UNPROVEN_CONTRACTS')
        if any(r['supported'] for r in value['recipes'].values()):
            raise ValueError('UNPROVEN_RECIPE_ALLOWED')
    host = read('host-refusal.json')
    if host['exit_code'] != 4 or host['state_unchanged'] is not True:
        raise ValueError('HOST_REFUSAL_CHANGED_STATE')
    baseline = read('baseline.json')
    for case in CASES:
        rows = read(case + '.json')
        check_zero(rows)
        if not all(r['ok'] is False and 'V11_SHARED_CONTRACT_NOT_READY' in r['code'] for r in rows):
            raise ValueError('RANK_REFUSAL:' + case)
        answer = read(case + '-restored.json')
        if answer['choices'] != baseline['choices'] or answer['usage'] != baseline['usage']:
            raise ValueError('INFERENCE_CHANGED_AFTER_REFUSAL:' + case)
    if not all('BOOT_CHANGED' in r['code'] for r in read('one-rank-stale-boot.json')):
        raise ValueError('SINGLE_RANK_BOOT_ERROR_NOT_SHARED')
    rollback = read('rollback-noop.json')
    check_zero(rollback)
    if not all(r['ok'] and r['value']['unchanged'] and not r['value']['foreign_owner'] for r in rollback):
        raise ValueError('NO_OWNER_ROLLBACK_NOT_NOOP')
    check_zero(read('audit-final.json'))
    return dict(status='PREWRITE_REFUSAL_A2_REVIEW_PASSED', files=len(manifests),
        source_manifest_sha256=state['source_manifest_sha256'],
        evidence_manifest_sha256=hashlib.sha256((root / 'SHA256SUMS.json').read_bytes()).hexdigest(),
        elapsed_seconds=state['elapsed_seconds'], cases=list(CASES), ranks=[0, 1],
        host_exit_code=4, all_ranks_refused_before_write=True, audit_zero=True,
        completions_top5_logprobs_usage_exact=True, full_logits_compared=False,
        bound_contracts=0, fault_enabled=False, qualification_granted=False,
        limitation='No startup artifact receipt; no positive dispatcher or mutation recovery claim',
        window_closed=True, isolation_removed=True)


if __name__ == '__main__':
    result = review(sys.argv[1])
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
