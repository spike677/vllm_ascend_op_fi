"""Recheck QSA reset and unchanged Worker identity from sealed role receipts."""
import argparse
import hashlib
import json
from pathlib import Path


def review(receipt, bootstrap, workers):
    members = workers[0]['value']['members']
    assert sorted(r['rank'] for r in workers) == sorted(members)
    assert all(r['ok'] and r['value']['members'] == members for r in workers)
    before = {r['rank']: r['value']['boot_id'] for r in bootstrap['ranks']}
    assert set(before) == set(members)
    cleanup = receipt['cleanup']
    assert receipt['exit_code'] == 0 and receipt['recovery_proven']
    assert cleanup['exit_code'] == 0 and cleanup['recovery_mode'] == 'STATE_RESET'
    assert cleanup['service_healthy'] and not cleanup['scheduler_paused']
    assert cleanup['health_check']['passed']
    rows = cleanup['state_recovery']['workers']
    assert sorted(r['rank'] for r in rows) == sorted(members)
    summaries = []
    for row in rows:
        assert row['ok']
        value = row['value']; evidence = value['evidence']
        assert value['boot_id'] == before[row['rank']], 'WORKER_REBUILT'
        assert value['request_state_resolved'] and evidence['mode'] == 'STATE_RESET'
        assert evidence['all_views_zero_verified'] and evidence['prefix_invalidated']
        assert evidence['old_snapshot_written'] is False
        assert evidence['logical_bytes'] > 0 and evidence['views'] > 0
        layers = evidence['layers']
        raw = sorted(n.removesuffix('.raw_key_cache') for n in layers if n.endswith('.raw_key_cache'))
        compressed = sorted(n.removesuffix('.compressed_key_cache') for n in layers if n.endswith('.compressed_key_cache'))
        assert raw and raw == compressed, 'QSA_RESET_OWNER_COVERAGE'
        assert all(n.removesuffix('.indexer') + '.attn' in layers for n in raw)
        assert 'vllm.models.qwen4_exp.common.qsa_indexer' in evidence['sources']
        assert 'vllm_ascend.models.qwen4_exp.qsa' in evidence['sources']
        summaries.append(dict(rank=row['rank'], boot_id=value['boot_id'], views=evidence['views'],
            logical_bytes=evidence['logical_bytes'], qsa_layers=len(raw),
            gdn_layers=sum(n.endswith('.linear_attn') for n in layers),
            all_views_zero_verified=True, old_snapshot_written=False, sources=evidence['sources']))
    return dict(status='PASSED', mode='STATE_RESET', same_worker_boots=True,
                ranks=summaries, health=cleanup['health_check'], qualification_granted=False)


def main():
    parser = argparse.ArgumentParser()
    for name in ('receipt','bootstrap','workers','output'): parser.add_argument(name)
    args = parser.parse_args()
    paths = [Path(getattr(args, name)) for name in ('receipt','bootstrap','workers')]
    result = review(*(json.loads(p.read_bytes()) for p in paths))
    result['files'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('ranks','health','files')}))


if __name__ == '__main__': main()
