"""M0/M1 evidence tables; retain historical candidates and failed attempts."""
import json,hashlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p))

def role_rows(window):
    from review_p3_live import output_effect
    catalogue=read(DOC/'p3-base65-catalogue-20261210.json')['entries']
    candidates=list(DOC.glob('p3-'+window+'-independent-review-*.json')) or list(DOC.glob('p3-'+window+'-role-review-*.json'))
    assert len(candidates)==1,'MILESTONE_REVIEW_MISSING:'+window
    review_path=candidates[0];review=read(review_path)
    raw=ROOT/'.codex-tmp/p3-live-20261210'/window/'originals'/window
    state=read(raw/'state.json');summary=read(raw/'p3-role-trials/summary.json')
    block=review['roles'];rows=block if isinstance(block,list) else block['results']
    receipts={sha(p):p for p in (raw/'p3-role-trials').glob('*.json')}
    output=[]
    for r in rows:
        receipt=receipts[r['receipt_sha256']];v=read(receipt)
        entry=next(x for x in summary['results'] if x['role']==r['role'] and
            (not r.get('internal_name') or x.get('internal_name')==r['internal_name']))
        positions=v.get('positions',[]);clean=v.get('cleanup',{})
        contract=next(x for x in catalogue if x['internal_name']==receipt.stem and x['public_name']==entry['public_name'])
        output.append(dict(window=window,candidate=state['candidate'],source_manifest_sha256=state['source_manifest_sha256'],
            image=state['profile'],role=r['role'],public_name=entry.get('public_name'),internal_name=receipt.stem,
            row=contract['row'],fidelity=contract['fidelity'],conditions=contract['required_conditions'],
            result=r['status'],hit=sum(x['applied'] for x in positions),read=sum(x['consumed'] for x in positions),
            failed=sum(x['failed'] for x in positions),changed_positions=sum(x['value_changed'] for x in positions),
            positions=len(positions),position_reasons=dict(Counter(x['reason'] for x in positions if x['reason'])),
            output_effect=output_effect(v),delta_nll=None,delta_nll_reason='Not measured in this role cohort',
            recovery_mode=clean.get('state_recovery',{}).get('mode','CLEAN_ROLLBACK' if v.get('recovery_proven') else None),
            recovery_proven=v.get('recovery_proven'),unchanged_before_arm=v.get('state_unchanged',False),
            recovery_criteria=clean.get('health_check',{}).get('method','historical strict criteria' if r['status']=='PASSED' else None),
            launch=ref(raw/'launch.json'),request_configuration=ref(raw/'validation.json'),
            receipt=ref(receipt),independent_review=ref(review_path),qualification_granted=False))
    return output

def latest_by_role(rows):
    selected={}
    for row in rows:selected[row['role']]=row
    return list(selected.values())

def main():
    original=role_rows('w18')+role_rows('w30')
    new=role_rows('w28')+role_rows('w29')
    # w28 contains all R1 variants; retain each record, choose a role
    # representative only for the separate role table.
    for window in ('w32','w33'):
        if list(DOC.glob('p3-'+window+'-independent-review-*.json')):new+=role_rows(window)
    tables=[]
    for image,records in [('026',original),('qwen4',new)]:
        latest=latest_by_role(records)
        assert len(latest)==17,'MILESTONE_ROLE_COVERAGE:'+image
        tables.append(dict(image=image,model='original Qwen3.8 artifact',roles=latest,
            counts=dict(Counter(x['result'] for x in latest)),history=records))
    r1=[]
    for window in ('w21','w28'):
        p=next(DOC.glob('p3-'+window+'-independent-review-*.json'));v=read(p)
        if 'daily' in v:
            rows=[dict(public_name=n,**item) for n,item in v['daily']['results'].items()]
            image=v['daily']['profile'];kind='historical named_recipe_daily_cycle'
        else:
            assert v['roles']['coverage_kind']=='NAMED_VARIANTS'
            rows=v['roles']['results'];image=v['context']['profile'];kind='named_variant_validation_profile'
        assert len(rows)==21
        r1.append(dict(window=window,image=image,source_manifest_sha256=v['source_manifest_sha256'],
            request_test=kind,results=rows,counts=dict(Counter(x['status'] for x in rows)),evidence=ref(p)))
    result=dict(schema='p3.m0-m1-milestone.v1',role_tables=tables,r1=r1,
        qualification_granted=False,all_67_recipes_claimed=False,
        interpretation='M0 requires executed per-item results and attributed failures. Role evidence is not qualification for every recipe. Candidate, request and recovery-policy differences remain explicit.',
        isolated_supplements=[ref(p) for p in sorted(DOC.glob('p3-w*-independent-review-*.json'))
            if read(p).get('roles',{}).get('coverage_kind')=='NAMED_VARIANTS_ISOLATED_SITES'])
    path=DOC/'p3-m0-m1-milestone-20261211.json';path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps(dict(roles=[dict(image=t['image'],counts=t['counts']) for t in tables],r1=[dict(image=t['image'],counts=t['counts']) for t in r1])))

if __name__=='__main__':main()
