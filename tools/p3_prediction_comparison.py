"""M1 retrospective comparison; exact named variant, image and candidate cohorts."""
import json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
def read(p):return json.loads(p.read_bytes())
def ref(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def compare(prediction,observations):
    keys={(v['public_name'],v['internal_name']):v for v in prediction['variants']}
    assert len(keys)==len(prediction['variants']),'DUPLICATE_PREDICTION'
    output=[]
    for entry,obs in observations:
        if not obs['same_granularity']:continue
        key=entry['public_name'],entry['internal_name'];p=keys[key]
        assert obs['result'] in ('PASSED','INDEPENDENTLY_PASSED','REFUSED','FAILED',
            'INDEPENDENTLY_FAILED','IN_PROCESS_RECOVERY_FAILED_SERVICE_REBUILT'),'UNKNOWN_RESULT_STATUS'
        actual=obs['result'] in ('PASSED','INDEPENDENTLY_PASSED');expected=p['prediction']=='CANDIDATE_SUPPORTED'
        output.append(dict(public_name=key[0],internal_name=key[1],row=entry['row'],
            prediction=p['prediction'],prediction_reason=p['reason'],observed=obs['result'],
            agrees=expected==actual,predicted_supported_but_failed=expected and not actual,
            attribution=None if expected==actual else 'PENDING_EXACT_RECEIPT_REVIEW',observation=obs))
    unique={(r['public_name'],r['internal_name']) for r in output}
    return dict(comparisons=output,measured_variants=len(unique),total_variants=len(keys),
        coverage=len(unique)/len(keys),observations=len(output),
        agreement=None if not output else sum(r['agrees'] for r in output)/len(output),
        predicted_supported_but_failed=sum(r['predicted_supported_but_failed'] for r in output),
        unresolved_discrepancies=sum(not r['agrees'] for r in output))

def main():
    pp=DOC/'p3-version-support-prediction-20261211.json';ep=DOC/'p3-variant-evidence-map-20261210.json'
    predictions=read(pp);evidence=read(ep);cohorts=defaultdict(list)
    for e in evidence['entries']:
        for o in e['recipe_observations']:
            if o['same_granularity']:cohorts[(o['deployment'],o['source_manifest_sha256'],o['test'])].append((e,o))
    results=[]
    for (image,manifest,test),observations in sorted(cohorts.items()):
        ps=[p for p in predictions['entries'] if p['image']==image and p['architecture']=='qwen38']
        assert len(ps)==1,'PREDICTION_COHORT_MISSING'
        results.append(dict(image=image,architecture='qwen38',source_manifest_sha256=manifest,
            request_test=test,**compare(ps[0],observations)))
    attribution_path=DOC/'p3-w28-discrepancy-review-20261211.json'
    if attribution_path.exists():
        for record in read(attribution_path)['entries']:
            for cohort in results:
                for row in cohort['comparisons']:
                    if (row['internal_name']==record['internal_name'] and row['observation']['window']==record['window']
                            and cohort['source_manifest_sha256']==record['source_manifest_sha256'] and not row['agrees']):
                        row['attribution']=dict(classification=record['classification'],reason=record['reason'],
                            evidence=ref(attribution_path),retest=record['isolated_retest_status'])
        for cohort in results:
            cohort['unresolved_discrepancies']=sum(r['attribution']=='PENDING_EXACT_RECEIPT_REVIEW' for r in cohort['comparisons'])
    role_comparisons=[]
    milestone=DOC/'p3-m0-m1-milestone-20261211.json'
    attributions={}
    for path in DOC.glob('p3-w*-discrepancy-review-*.json'):
        for row in read(path)['entries']:
            attributions[(row['window'],row['internal_name'])]=dict(classification=row['classification'],reason=row['reason'],evidence=ref(path))
    if milestone.exists():
        for table in read(milestone)['role_tables']:
            prediction=next(p for p in predictions['entries'] if p['image']==table['image'] and p['architecture']=='qwen38')
            by_name={(r['public_name'],r['internal_name']):r for r in prediction['variants']}
            rows=[]
            for r in table['roles']:
                p=by_name[(r['public_name'],r['internal_name'])]
                agrees=(p['prediction']=='CANDIDATE_SUPPORTED')==(r['result']=='PASSED')
                reason=attributions.get((r['window'],r['internal_name']))
                assert agrees or reason,'UNATTRIBUTED_ROLE_DIFFERENCE:'+r['role']
                rows.append(dict(role=r['role'],internal_name=r['internal_name'],public_name=r['public_name'],
                    candidate=r['candidate'],observed=r['result'],prediction=p['prediction'],agrees=agrees,
                    attribution=reason,evidence=r['independent_review']))
            role_comparisons.append(dict(image=table['image'],measured_roles=len(rows),total_roles=17,
                comparisons=rows,agreement=sum(x['agrees'] for x in rows)/len(rows),
                predicted_supported_but_failed=sum(not x['agrees'] and x['prediction']=='CANDIDATE_SUPPORTED' for x in rows),
                scope='Exact representative recipe only. Role coverage is not 67-recipe qualification.',evidence=ref(milestone)))
    result=dict(schema='p3.retrospective-comparison.v1',prediction=ref(pp),evidence=ref(ep),cohorts=results,role_comparisons=role_comparisons,
        role_trials_not_counted_as_named_variants=True,qualification_granted=False,
        explanation='M1 retrospective, not M4 pre-device prediction. Request sets and candidate identities are not pooled; coverage denominator is 67 internal recipes.')
    p=DOC/'p3-prediction-comparison-20261211.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps([{k:v for k,v in r.items() if k!='comparisons'} for r in results]))
if __name__=='__main__':main()
