"""Independent dense-MLA state reset coverage and same-Worker proof."""
import argparse,hashlib,json
from pathlib import Path

def review(receipt,bootstrap,workers,layer_count):
    members=workers[0]['value']['members']
    assert sorted(r['rank'] for r in workers)==sorted(members)
    assert all(r['ok'] and r['value']['members']==members for r in workers)
    boots={r['rank']:r['value']['boot_id'] for r in bootstrap['ranks']}
    assert len(boots)==len(bootstrap['ranks']) and set(boots)==set(members)
    cleanup=receipt['cleanup']
    assert receipt['exit_code']==0 and receipt['recovery_proven']
    assert cleanup['exit_code']==0 and cleanup['recovery_mode']=='STATE_RESET'
    assert cleanup['service_healthy'] and not cleanup['scheduler_paused']
    assert cleanup['health_check']['passed']
    rows=cleanup['state_recovery']['workers']
    assert sorted(r['rank'] for r in rows)==sorted(members)
    summaries=[]
    expected={f'model.layers.{i}.self_attn.attn' for i in range(layer_count)}
    for row in rows:
        assert row['ok'];value=row['value'];ev=value['evidence']
        assert value['boot_id']==boots[row['rank']],'WORKER_REBUILT'
        assert value['request_state_resolved'] and ev['mode']=='STATE_RESET'
        assert ev['all_views_zero_verified'] and ev['prefix_invalidated'] and ev['old_snapshot_written'] is False
        assert set(ev['layers'])==expected and len(ev['layers'])==layer_count,'MLA_LAYER_COVERAGE'
        assert ev['views']==2*layer_count and ev['logical_bytes']>0,'MLA_VIEW_COVERAGE'
        assert {'vllm_ascend.ops.mla','vllm_ascend.attention.mla_v1','vllm_ascend.core.kv_cache_interface'}<=set(ev['sources'])
        summaries.append(dict(rank=row['rank'],boot_id=value['boot_id'],layers=layer_count,views=ev['views'],logical_bytes=ev['logical_bytes']))
    return dict(status='PASSED',same_worker_boots=True,mode='STATE_RESET',ranks=summaries,
                all_views_zero_verified=True,old_snapshot_written=False,qualification_granted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('window');p.add_argument('--layers',required=True,type=int);a=p.parse_args()
    base=Path(__file__).resolve().parents[1]/'.codex-tmp/p3-live-20261210'/a.window/'originals'/a.window
    paths=[base/'p3-role-trials/b3.row18.norm_output.json',base/'bootstrap.json',base/'actual-workers.json']
    result=review(*(json.loads(p.read_bytes()) for p in paths),a.layers)
    result['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    out=base.parents[1]/'mla-reset-review.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
