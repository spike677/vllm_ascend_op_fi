"""Independent release gate over row26 originals, without modifying the run."""
import argparse,hashlib,json
from pathlib import Path


def review(folder,source):
    folder=Path(folder);files={}
    def read(name):
        p=folder/name;raw=p.read_bytes();files[name]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    original=read('review.json');baseline=read('baseline/summary.json');fault=read('fault/summary.json');restored=read('restored/summary.json')
    query=read('query.json')['response'];audit=read('audit.json')['response']
    checks=dict(original_pass=original['status']=='PASSED' and original['source_manifest_sha256']==source,
        sixteen_requests=len(baseline)==len(fault)==len(restored)==16,
        rank_set={r['rank'] for r in query['ranks']}=={0,1},
        each_rank_sixteen_layers=all(len(r['value']['targets'])==16 for r in query['ranks']),
        consumed_every_layer=all(r['ok'] and not r['value']['failure'] and all(t['applied']>0 and t['applied']==t['consumed'] and t['failed']==0 for t in r['value']['targets']) for r in query['ranks']),
        effect=any(c['answer_changed'] or c['nonfinite'] for c in original['checks']),
        exact_restore=all(a['choices']==b['choices'] and a['hashes']==b['hashes'] for a,b in zip(baseline,restored)),
        no_hang=all(f['seconds']<=min(5*b['seconds'],300) for b,f in zip(baseline,fault)),
        rank_logits_equal=all({h['rank'] for h in row['hashes']}=={0,1} and len({tuple(h['steps']) for h in row['hashes']})==1 for stage in (baseline,restored) for row in stage),
        audit_zero={r['rank'] for r in audit['ranks']}=={0,1} and all(r['ok'] and r['value']['owner'] is None and not r['value']['recovery_required'] and all(r['value'][k]==0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions','hccl_state','hccl_buffer_bytes')) for r in audit['ranks']))
    return dict(status='PASSED' if all(checks.values()) else 'FAILED',checks=checks,source_manifest_sha256=source,
        max_fault_baseline_ratio=max(f['seconds']/b['seconds'] for b,f in zip(baseline,fault)),
        changed=sum(c['answer_changed'] for c in original['checks']),nonfinite=sum(c['nonfinite'] for c in original['checks']),
        originals_sha256=files,qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('source');p.add_argument('output');a=p.parse_args()
    result=review(a.folder,a.source)
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result));raise SystemExit(0 if result['status']=='PASSED' else 1)
