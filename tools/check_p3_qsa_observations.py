"""Recount original survey events without inferring absent computation."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os

CHECKOUT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('DCAT_P3_FACTS_ROOT', str(CHECKOUT)))
DOCS = CHECKOUT / 'docs/v1.1-20261206/entry-audit-20261207'


def main():
    base = ROOT / '.codex-tmp/v2-20261209/qwen4-w01'
    files = [base / 'survey-before.json', *sorted(base.glob('capture-page-*.json'))]
    identities = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    events = defaultdict(dict)
    for p in files[1:]:
        for rank in json.loads(p.read_bytes())['ranks']:
            for event in rank['events']:
                previous = events[rank['rank']].setdefault(event['sequence'], event)
                assert previous == event, 'CONFLICTING_EVENT'
    survey = json.loads(files[0].read_bytes())
    complete = json.loads((base/'capture-completeness.json').read_bytes())
    identities[(base/'capture-completeness.json').relative_to(ROOT).as_posix()] = hashlib.sha256((base/'capture-completeness.json').read_bytes()).hexdigest()
    rows = []
    for rank in survey['ranks']:
        records = list(events[rank['rank']].values())
        receipt = next(r for r in complete if r['rank'] == rank['rank'])
        assert receipt['complete'] and not receipt['truncated'] and not receipt['errors']
        assert len(records) == receipt['total_events'] and sorted(events[rank['rank']]) == list(range(receipt['total_events']))
        ops = [e for e in records if e['kind'] == 'operator']
        counts = Counter(e['name'] for e in ops)
        qsa = [e for e in ops if e['name'] == 'vllm::ascend_qsa_shared_dynamic_quant']
        modules = rank['model_capabilities']['modules']
        sites = [m for m in modules if m['path'].rsplit('.', 1)[-1] in ('qkv_proj', 'index_qk_proj')]
        outputs = Counter(e['site'] for e in records if e['kind'] == 'module_output')
        direct_ops = Counter(e['module_stack'][-1] for e in ops if e.get('module_stack'))
        rows.append(dict(rank=rank['rank'], events=len(records), operator_counts=dict(sorted(counts.items())),
            qsa_calls=len(qsa), qsa_frames=sorted({e['frame'] for e in qsa}),
            qsa_sites=dict(Counter(e['module_stack'][-1] if e.get('module_stack') else '<unattributed>' for e in qsa)),
            qsa_schemas=sorted({e['schema'] for e in qsa}),
            quant_operator_counts={n: counts[n] for n in ('npu::npu_dynamic_quant', 'npu::npu_quant_matmul', 'npu::npu_grouped_matmul')},
            cache_named_operators={n: v for n, v in counts.items() if any(s in n.lower() for s in ('cache', 'scatter', 'reshape_and'))},
            projections=[dict(path=m['path'], weight=m.get('parameters', {}).get('weight'),
                quantization=m.get('quantization'), module_output_count=outputs[m['path']], direct_operator_count=direct_ops[m['path']]) for m in sites]))
    qsa_path = ROOT/'.codex-tmp/q4full/vllm_ascend/models/qwen4_exp/qsa.py'
    qsa_sha = hashlib.sha256(qsa_path.read_bytes()).hexdigest()
    matched = [m['forward'] for r in survey['ranks'] for m in r['model_capabilities']['modules']
        if (m.get('forward') or {}).get('source_path', '').endswith('/vllm_ascend/models/qwen4_exp/qsa.py')]
    assert matched and all(f['source_sha256'] == qsa_sha for f in matched)
    identities[qsa_path.relative_to(ROOT).as_posix()] = qsa_sha
    result = dict(schema='dcat.p3.qsa-observation-audit.v1', sources=identities, ranks=rows,
        audit_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        conclusion='Existing capture does not expose inner quantization/cache operations. Absence in capture is not absence of implementation.',
        dispatch_suspension_cause='INFERENCE_PENDING_NESTED_OBSERVER_TEST_AND_DEVICE_CONFIRMATION',
        shared_function_vs_prequantized_data_vs_fused_output='ADAPTATION_GAP_TO_VERIFY',
        matching_runtime_source=dict(qsa_sha256=qsa_sha,
            prepared_branch='One PreparedLinearInput is passed to main quant_method.apply, then to indexer projection (directly or via _run_qsa).',
            module_hook_gap='Prepared branches call quant_method.apply directly and bypass projection Module.forward.',
            fused_branch='fuse_indexer_projection selects a different branch; capture its live flag and actual tensor/scale identities before attributing a deployed path.'),
        injection_executed=False)
    (DOCS/'p3-qsa-observation-audit-20261210.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps([dict(rank=r['rank'], events=r['events'], qsa_calls=r['qsa_calls'], qsa_frames=len(r['qsa_frames']),
        qsa_sites=len(r['qsa_sites']), quant_operator_counts=r['quant_operator_counts'], cache_named_operators=r['cache_named_operators'],
        projection_count=len(r['projections']), projection_outputs=sum(p['module_output_count'] for p in r['projections']),
        projection_direct_ops=sum(p['direct_operator_count'] for p in r['projections'])) for r in rows], ensure_ascii=False))


if __name__ == '__main__':
    main()
