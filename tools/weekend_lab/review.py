"""Offline independent check. Never reissues a failed attempt."""
import sys,hashlib,json
from archive import BASE,ROOT,sha
sys.path.insert(0,str(ROOT/'.codex-tmp/contracts-candidates/p3-core-misdirect-effect-20261212/source'))
from review_p3_live import review_cleanup,review_positions,output_effect
from p3_live_checks import audit_members
from independent_weekend_matrix import P,matrix
def load(p):return json.loads(p.read_bytes())
def review(label):
    root=BASE/('dcat-blue-'+label)
    hashes=load(root/'SHA256SUMS.json')
    assert load(root/'state.json')['closed']
    for path,h in hashes.items():assert sha((root/path).read_bytes())==h,path
    candidate=load(root/'installed-identity.json')
    assert candidate['source_manifest_sha256']=='066ea045d627f3d537f6eddd10940bf46ce40b6455b256f1c98199abb5106a6e'
    rows=[];members=(0,1)
    plan=load(root/'plan.json')
    if 'image' in plan:
        assert plan['image'] in load(root/'launch.json')
        assert plan['config_sha256']==load(root/'model-selection.json')['config_sha256']
    for item in plan['rows']:
        n=item['internal_name'];p=root/('trial-'+n+'.json')
        data=dict(internal_name=n,prediction=item.get('state','EXPECTED_OPEN'),outcome='NOT_OBSERVED')
        rows.append(data)
        if not p.exists():continue
        x=load(p)
        data.update(receipt_sha256=hashes[p.name],code=x.get('code'),outcome='UNRESOLVED')
        audit=root/('audit-'+n+'.json')
        if not audit.exists():continue
        for v in load(audit).values():audit_members(v,members)
        positions=x.get('positions') or []
        data.update(changed=any(r['value_changed'] for r in positions),applied=sum(r['applied'] for r in positions),
            consumed=sum(r['consumed'] for r in positions),failed=sum(r['failed'] for r in positions),
            readers=sorted({op['operator'] for r in positions for op in r.get('operations',[]) if op['numeric_consumer']}),
            reset=False)
        assert not x.get('qualification_granted') and not x.get('cache_hit')
        if x.get('state_unchanged') is True and x['exit_code'] and not positions and not x.get('recovery_required'):
            data['outcome']='REFUSED_BEFORE_ARM';continue
        if (x.get('cleanup') or {}).get('exit_code')!=0:continue
        ranks=x['inject']['ranks']
        assert sorted(r['rank'] for r in ranks)==[0,1]
        recipe=ranks[0]['value']['recipe'];assert recipe['name']==n
        kind=recipe['kind']
        review_cleanup(root,n,x,members,root/'bootstrap.json',kind)
        data.update(reset=True,outcome='FAILED',effect=output_effect(x)['status'])
        if x['exit_code']==0:
            review_positions(x,load(root/('binding-'+n+'.json')),kind,members)
            data.update(outcome='PASSED')
    out=dict(label=label,original_manifest=sha((root/'SHA256SUMS.json').read_bytes()),rows=rows,qualification_granted=False,
             mode=plan.get('mode','sampling'),forecast_sha=plan.get('frozen_sha256'))
    if plan.get('mode')=='--blue-holdout':out['score']=matrix(rows)
    (P/(label+'-review.json')).write_bytes((json.dumps(out,indent=2)+'\n').encode())
    from collections import Counter
    print(label,Counter(d['outcome'] for d in rows))
if __name__=='__main__':review(sys.argv[1])
