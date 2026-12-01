"""Independent checks of per-rank product evidence; never grants A3 qualification."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def review_report(r):
    # Semantic review is independent of the legacy job-directory layout.
    assert r['missing_permit']['exit_code']==4
    assert len(r['scopes'])==2 and r['scopes'][0]['owner']!=r['scopes'][1]['owner']
    assert r['scopes'][0]['members']==r['scopes'][1]['members']
    row6=r['mechanism']=='external.row6_rope_clip4096'
    counts=[]
    for s in r['scopes']:
        assert s['first_token_logits_changed'] and s['recovery_exact']
        assert s['normal']['trace']==s['off']['trace']==s['health']['trace']
        assert s['disable']['enabled'] is False
        assert {x['rank'] for x in s['audit']}=={0,1}
        assert all(all(x[k]==0 for k in ('leases','owners','bindings','wrappers')) for x in s['audit'])
        if row6:assert s['short_negative_exact']
        requests=s['status']['requests'];assert len(requests)==(2 if row6 else 1)
        for req in requests:
            assert {x['rank'] for x in req['ranks']}=={0,1}
            for rank in req['ranks']:
                c=rank['coverage'];assert c['failed']==0
                assert c['eligible']==c['attempted']==c['applied']==c['consumed']==c['restored']
                assert 0<=c['changed']<=c['applied']<=c['observed']
                assert c['observed']==64
                assert c['eligible'] in ((0,64) if row6 else (16,))
                for site in rank['sites']:
                    if site['eligible']:
                        assert site['consumed'] and site['restored'] and site['consumer_operator']
                        assert site['before_sha256']==site['restored_sha256']
                counts.append(dict(owner=s['owner'],rank=rank['rank'],request_id=req['request_id'],coverage=c))
        for rank in (0,1):
            assert sum(x['coverage']['eligible'] for x in counts if x['owner']==s['owner'] and x['rank']==rank)==(64 if row6 else 16)
    report=dict(status='PASSED_BLUE_COMBINATION' if row6 else 'EFFECT_AND_RECOVERY_PASSED_ORIGINAL_ROOT_UNPROVEN',
        mechanism=r['mechanism'],source_manifest_sha256=r['source_manifest_sha256'],
        same_workers_two_owners=True,first_token_logits_changed=True,
        region_restore_exact=True,off_health_full_hidden_logits_exact=True,resources_zero=True,coverage=counts,
        qualification_granted=False,limitation=None if row6 else 'B8_INTERNAL_TILING_CORRESPONDENCE_UNPROVEN',
        )
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
    root=HERE/'evidence'/a.attempt;r=json.loads((root/'evidence/report.json').read_bytes())
    end=json.loads((root/'exit.json').read_bytes());assert end['exit_code']==0 and end['isolation_removed']
    assert r['source_manifest_sha256']==sha(root/'source_manifest.json')
    report=review_report(r)
    report.update(attempt=a.attempt,receipt_sha256=sha(root/'evidence/report.json'),ended_utc=end['ended_utc'],isolation_removed=True)
    (HERE/(a.attempt+'-review.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['status'])
if __name__=='__main__':main()
