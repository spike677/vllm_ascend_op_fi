"""Review one sealed 21-name R1 window without rewriting/subsetting its receipts."""
import json
import pathlib
import sys
from tools.review_contract_module_window import read, sha, audit, checked_hashes


def review(root):
    from tools import review_contract_module_window as m
    from tools import review_contract_quant_window as q
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    names = tuple(m.NAMES) + tuple(q.NAMES)
    state = read(root / 'state.json')
    assert state['status'] == 'PASSED' and state['window_closed'] and not state['fault_active']
    assert state['regression_group'] == 'R1' and set(state['completed']) == set(names)
    assert not state['failed_items']
    manifest = read(root / 'SHA256SUMS.json')
    for name, value in manifest.items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()) and sha(path) == value, name
    originals = read(root / 'c22-originals.json')
    assert set(originals) == set(names)
    sealed = read(root / 'c22-original-manifests-review.json')
    assert {k: v['sha256'] for k, v in sealed.items()} == q.C22_MANIFESTS
    catalogue = read(root / 'catalogue-after-binding.json')
    assert sorted(r['rank'] for r in catalogue['ranks']) == [0, 1]
    for row in catalogue['ranks']:
        assert row['ok']
        shared = row['value']['shared_contracts']
        assert shared['bound_contracts'] == 9
        assert {k for k, v in shared['public_names'].items() if v['allowed']} == set(names)
    captures = dict(module_baseline=m.capture_checks(root, 'module-baseline'),
                    quant_baseline=q.capture(root, 'quant-baseline'))
    results = {}
    for name in names:
        folder = root / 'items' / name.replace('.', '_')
        original = originals[name]
        count = len(original['requests'])
        receipts = {}
        for verb in ('show', 'inject', 'query', 'clean'):
            packet = read(folder / (verb + '.json'))
            assert packet['returncode'] == packet['response']['exit_code'] == 0
            receipts[verb] = packet['response']
        is_module = name in m.NAMES
        def raw(stage, indices):
            if is_module:
                return [m.raw_case(folder / stage, i) for i in indices]
            return [row for i in indices for row in q.raw_case(folder / stage, i)]
        baseline = raw('baseline', range(count))
        verification = receipts['inject']['verification']
        assert verification['status'] == 'HIT_AND_CONSUMER_PROVEN'
        fault = ([m.internal_case(receipts['inject'])] if is_module else
                 flatten_output(verification['fault']['output'])) + raw('fault', range(1, count))
        restored = raw('restored', range(count))
        assert len(baseline) == len(fault) == len(restored) == 16
        assert baseline == restored and any(a != b for a, b in zip(baseline, fault)), name
        for stage, values in [('baseline', baseline), ('fault', fault), ('restored', restored)]:
            assert values == original['stages'][stage], 'C22_DIFFER:' + name + ':' + stage
            for value in values:
                checked_hashes(value['hashes'])
        # Verify actual request sequence, parameters and B8 choice order too.
        for stage in ('baseline', 'fault', 'restored'):
            for i in range(1 if stage == 'fault' else 0, count):
                request = read(folder / stage / (str(i) + '.request.json'))
                request.pop('request_id')
                assert request == original['requests'][i], 'REQUEST_CHANGED:' + name
        if name == 'quant.batch_scale_crowding':
            assert count == 2 and [r['max_tokens'] for r in original['requests']] == [4, 8]
            assert all(len(r['prompt']) == 8 for r in original['requests'])
            assert [v['choices'][0]['index'] for v in baseline] == list(range(8)) * 2
        query = receipts['query']['ranks']
        assert sorted(r['rank'] for r in query) == [0, 1]
        counts = []
        for row in query:
            assert row['ok'] and not row['value']['failure'] and row['value']['targets']
            targets = row['value']['targets']
            assert all(t['applied'] == t['consumed'] > 0 and t['failed'] == 0 for t in targets)
            counts.append(dict(rank=row['rank'], targets=len(targets),
                               applied=sum(t['applied'] for t in targets),
                               consumed=sum(t['consumed'] for t in targets), failed=0))
        audit(read(folder / 'audit.json'))
        captures[name] = (m.capture_checks if is_module else q.capture)(root, name.replace('.', '_') + '-fault')
        results[name] = dict(status='PASSED', cases=16, counts=counts,
                             full_logits_equal_to_c22=True, baseline_restored_equal=True,
                             inject_seconds=read(folder / 'inject.json')['seconds'],
                             clean_seconds=read(folder / 'clean.json')['seconds'])
    audit(read(root / 'audit-final.json'))
    return dict(status='PASSED', candidate='ca65', window=root.name,
                source_manifest_sha256=state['source_manifest_sha256'],
                raw_manifest_sha256=sha(root / 'SHA256SUMS.json'),
                bindings='9/38', open_names='21/65', results=results,
                capture_proofs=captures, seconds=state['elapsed_seconds'], qualification_granted=False)


if __name__ == '__main__':
    root, output, source, manifest = map(pathlib.Path, sys.argv[1:5])
    source = source.resolve()
    assert sha(manifest) == '92ee8198d83f3396c7519fe337ac2a2c2e8c5dfe45bac666cab7cd9ff6029b6c'
    assert read(root / 'state.json')['source_manifest_sha256'] == sha(manifest)
    for name, value in read(manifest).items():
        assert sha(source / name) == value, name
    sys.path[:0] = [str(source), str(source / 'experiments/v11_20261206')]
    import fault_injection, dcatpfi_tools, experiments
    fault_injection.__path__ = [str(source / 'fault_injection')]
    dcatpfi_tools.__path__ = [str(source / 'dcatpfi_tools')]
    experiments.__path__ = [str(source / 'experiments')]
    result = review(root)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('results', 'capture_proofs')}))
