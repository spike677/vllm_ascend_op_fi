"""Independent raw-receipt review; never installs a binding or runs inference."""
import hashlib
import json
import pathlib
import sys

NAMES = ('activation.swiglu_precision', 'mlp.contribution_loss', 'norm.output_gain',
         'projection.nonfinite', 'norm.variance_over', 'norm.variance_under',
         'activation.bitflip_sign', 'activation.bitflip_exponent', 'activation.zero',
         'activation.random', 'activation.precision', 'activation.nan', 'activation.inf')
ZERO = ('active_hooks', 'kv_leases', 'method_pins', 'snapshots', 'native_regions',
        'hccl_state', 'hccl_buffer_bytes', 'pending')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_checks(root, label):
    # Rebuild the complete report from every original page and replay the
    # strict dataflow checker, rather than trusting its saved PASS string.
    from fault_injection.b3.module_contracts import review as review_capture
    summaries = read(root / (label + '-capture-summary.json'))
    results = []
    assert sorted(r['rank'] for r in summaries) == [0, 1]
    for row in summaries:
        report = {k: v for k, v in row['value'].items() if k not in ('page_count', 'total_events', 'review')}
        report['pages'] = []
        for index in range(row['value']['page_count']):
            page = read(root / (label + '-capture-page-%05d.json' % index))
            matches = [r for r in page if r['rank'] == row['rank']]
            assert len(matches) == 1 and matches[0]['ok']
            report['pages'].append(matches[0]['value'])
        result = review_capture(report)
        results.append(dict(rank=row['rank'], sites=len(result['sites']), frames=len(result['frames']),
                            report_sha256=report['sha256'], observed_schemas=result['observed_schemas']))
    return results


def choices(rows):
    return [dict(index=r['index'], text=r.get('text'), message=r.get('message'),
                 finish_reason=r.get('finish_reason')) for r in rows]


def checked_hashes(rows):
    assert sorted(r['rank'] for r in rows) == [0, 1], 'MISSING_RANK'
    values = sorted(rows, key=lambda r: r['rank'])
    assert values[0]['steps'] == values[1]['steps'] and values[0]['steps'], 'RANK_LOGITS_DIFFER'
    assert all(len(h) == 64 and all(c in '0123456789abcdef' for c in h)
               for h in values[0]['steps']), 'LOGITS_SHA_INVALID'
    return values


def audit(rows):
    assert sorted(r['rank'] for r in rows) == [0, 1], 'AUDIT_RANKS'
    for r in rows:
        assert r['ok'], 'AUDIT_RPC_FAILED'
        a = r.get('audit', r['value'].get('audit', r['value']))
        assert a['owner'] is None and not a['recovery_required'], 'AUDIT_OWNER_OR_RECOVERY'
        assert all(a[k] == 0 for k in ZERO), 'AUDIT_NONZERO'


def raw_case(folder, index):
    request = read(folder / (str(index) + '.request.json'))
    response = read(folder / (str(index) + '.response.json'))
    ranks = read(folder / (str(index) + '.evidence.json'))
    hashes = []
    for r in ranks:
        assert r['ok'], 'EVIDENCE_RPC_FAILED'
        items = r['value']['requests']
        assert len(items) == 1
        rid, steps = next(iter(items.items()))
        assert rid.startswith('cmpl-' + request['request_id'] + '-0'), 'REQUEST_JOIN'
        assert all(s['request_row_join'] for s in steps), 'LOGITS_ROW_JOIN'
        hashes.append(dict(rank=r['rank'], steps=[s['logits_sha256'] for s in steps]))
    return dict(choices=choices(response.get('choices', [])),
                nonfinite=response.get('status') == 'NONFINITE_RESULT', hashes=checked_hashes(hashes))


def internal_case(receipt):
    v = receipt['verification']
    assert v['status'] == 'HIT_AND_CONSUMER_PROVEN', 'INJECT_NOT_VERIFIED'
    output = v['fault']['output']
    hashes = []
    for r in output['logits']:
        assert len(r['requests']) == 1 and r['requests'][0]['index'] == [0]
        hashes.append(dict(rank=r['rank'], steps=[s['logits_sha256'] for s in r['requests'][0]['steps']]))
    return dict(choices=choices(output['choices']), nonfinite=output['nonfinite'], hashes=checked_hashes(hashes))


def review(root):
    state = read(root / 'state.json')
    assert state['status'] == 'PASSED' and state['window_closed'] and not state['fault_active'], 'WINDOW_NOT_COMPLETE'
    manifest = read(root / 'SHA256SUMS.json')
    for name, expected in manifest.items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()), 'MANIFEST_PATH'
        assert sha(path) == expected, 'RAW_SHA:' + name
    sealed = read(root / 'c22-original-manifests-review.json')
    assert set(sealed) == {'a06', 'a19'} and all(v['files'] > 0 and not v['mismatches'] for v in sealed.values())
    originals = read(root / 'c22-originals.json')
    assert set(originals) == set(NAMES) and set(state['completed']) == set(NAMES)
    catalogue = read(root / 'catalogue-after-binding.json')
    distributions = []
    for r in catalogue['ranks']:
        shared = r['value']['shared_contracts']
        assert shared['bound_contracts'] == 6
        assert {n for n, v in shared['public_names'].items() if v['allowed']} == set(NAMES)
        distributions.append(shared['name_states'])
    assert distributions[0] == distributions[1]
    capture_proofs = {'baseline': capture_checks(root, 'baseline')}
    results = {}
    for name in NAMES:
        folder = root / 'items' / name.replace('.', '_')
        receipts = {}
        for verb in ('show', 'inject', 'query', 'clean'):
            item = read(folder / (verb + '.json'))
            assert item['returncode'] == item['response']['exit_code'] == 0, verb
            receipts[verb] = item['response']
        baseline = [raw_case(folder / 'baseline', i) for i in range(16)]
        fault = [internal_case(receipts['inject'])] + [raw_case(folder / 'fault', i) for i in range(1, 16)]
        restored = [raw_case(folder / 'restored', i) for i in range(16)]
        assert baseline == restored, 'RESTORATION:' + name
        assert any(a != b for a, b in zip(baseline, fault)), 'NO_EFFECT:' + name
        for stage, actual in (('baseline', baseline), ('fault', fault), ('restored', restored)):
            assert actual == originals[name]['stages'][stage], 'C22_DIFFER:' + name + ':' + stage
        rank_counts = []
        for r in receipts['query']['ranks']:
            assert r['ok'] and not r['value']['failure'] and r['value']['targets']
            targets = r['value']['targets']
            assert all(t['applied'] > 0 and t['applied'] == t['consumed'] and t['failed'] == 0 for t in targets)
            rank_counts.append(dict(rank=r['rank'], targets=len(targets), applied=sum(t['applied'] for t in targets),
                                    consumed=sum(t['consumed'] for t in targets), failed=sum(t['failed'] for t in targets)))
        audit(read(folder / 'audit.json'))
        capture_proofs[name] = capture_checks(root, name.replace('.', '_') + '-fault')
        results[name] = dict(status='PASSED', cases=16, full_logits_equal_to_c22=True,
                             baseline_restored_equal=True, counts=rank_counts,
                             inject_seconds=read(folder / 'inject.json')['seconds'],
                             clean_seconds=read(folder / 'clean.json')['seconds'])
    audit(read(root / 'audit-final.json'))
    return dict(status='PASSED', source_manifest_sha256=state['source_manifest_sha256'],
                raw_manifest_sha256=sha(root / 'SHA256SUMS.json'), bindings='6/38', open_names='13/65',
                name_states=distributions[0], results=results, qualification_granted=False,
                c22_manifests=sealed, capture_proofs=capture_proofs, seconds=state['elapsed_seconds'])


if __name__ == '__main__':
    source = pathlib.Path(sys.argv[3]).resolve()
    manifest = pathlib.Path(sys.argv[4])
    assert sha(manifest) == read(pathlib.Path(sys.argv[1]) / 'state.json')['source_manifest_sha256']
    for name, expected in read(manifest).items():
        assert sha(source / name) == expected, 'REVIEW_SOURCE_DRIFT:' + name
    sys.path.insert(0, str(source))
    # Candidates contain the B3 subpackage, not the legacy parent's __init__.
    # Pin that subpackage explicitly so a cwd checkout cannot shadow it.
    import fault_injection
    fault_injection.__path__ = [str(source / 'fault_injection')]
    from fault_injection.b3 import module_contracts
    assert pathlib.Path(module_contracts.__file__).resolve().is_relative_to(source), 'REVIEW_IMPORT_SOURCE'
    result = review(pathlib.Path(sys.argv[1]))
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('results', 'c22_manifests', 'capture_proofs')}))
