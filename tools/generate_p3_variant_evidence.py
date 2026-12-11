"""Freeze the base catalogue and join evidence at named-recipe granularity."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p,pointer=''):return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),pointer=pointer)

def main():
    seed=DOC/'fault-contracts-41.source.json'
    generic=DOC/'generic-primitive-contracts-20.source.json'
    entries=[]
    for i,row in enumerate(read(seed)['contracts']):
        for j,impl in enumerate(row['current_implementations']):
            for name in impl['public_names']:
                entries.append(dict(row=row['row'],public_name=name,internal_name=impl['internal_name'],
                    component_role=impl['logical_scope'],handler=impl['handler'],
                    required_conditions=row['equivalence_criteria'],fidelity=impl['fidelity'],
                    contract=ref(seed,f'/contracts/{i}/current_implementations/{j}')))
    for i,item in enumerate(read(generic)['contracts']):
        entries.append(dict(row=None,public_name=item['public_name'],internal_name=item['internal_name'],
            component_role=item['scope'],handler=item.get('parameters',{}),
            required_conditions=item['contract_axes'],fidelity='generic_primitive',contract=ref(generic,f'/contracts/{i}')))
    names=sorted({r['public_name'] for r in entries})
    assert len(names)==65 and len(entries)==67
    catalogue=dict(schema='p3.base-catalogue.v1',version='base65-20261210',names=names,
        entries=entries,source_contracts=[ref(seed),ref(generic)],new_names=[])
    path=DOC/'p3-base65-catalogue-20261210.json'
    encoded=json.dumps(catalogue,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if path.exists():assert path.read_text(encoding='utf8')==encoded,'BASE_CATALOGUE_CHANGED'
    else:path.write_text(encoded,encoding='utf8',newline='\n')
    multiplicity=Counter(r['public_name'] for r in entries)
    reviews=[(p,read(p)) for p in sorted(DOC.glob('p3-w*-independent-review-*.json'))]
    assert len({v['window'] for _,v in reviews})==len(reviews),'DUPLICATE_WINDOW_REVIEW'
    out=[]
    for item in entries:
        observations=[]
        for p,review in reviews:
            daily=review.get('daily',{})
            result=daily.get('results',{}).get(item['public_name'])
            if result is None:
                roles=review.get('roles',{})
                kind=roles.get('coverage_kind')
                if kind not in ('NAMED_VARIANTS','NAMED_VARIANTS_ISOLATED_SITES'):continue
                matching=[(i,r) for i,r in enumerate(roles['results'])
                          if r.get('public_name')==item['public_name'] and r.get('internal_name')==item['internal_name']]
                assert len(matching)<=1,'DUPLICATE_NAMED_RESULT'
                if not matching:continue
                i,result=matching[0]
                observations.append(dict(window=review['window'],source_manifest_sha256=review['source_manifest_sha256'],
                    deployment=review['context']['profile'],context=review['context'],
                    test='named_variant_validation_profile' if kind=='NAMED_VARIANTS' else 'isolated_site_supplement',
                    same_granularity=kind=='NAMED_VARIANTS',result=result['status'],positions=result.get('positions'),
                    scope=result.get('scope','simultaneous configured target set'),
                    isolated_sites=len(result.get('isolated_sites',[])),prior_proven_sites=len(result.get('prior_proven_sites',[])),
                    output_effect=result.get('output_effect'),recovery_method=result.get('recovery_method',result.get('recovery_mode')),
                    criteria_version='PLAN-v1.1 pre-arm calibration and engineering recovery',
                    evidence=ref(p,'/roles/results/'+str(i))))
                continue
            same_recipe=multiplicity[item['public_name']]==1 or result.get('internal_name')==item['internal_name']
            observations.append(dict(window=review['window'],source_manifest_sha256=review['source_manifest_sha256'],
                deployment=daily['profile'],test='named_recipe_daily_cycle',same_granularity=same_recipe,
                result=result['status'] if same_recipe else 'AMBIGUOUS_PUBLIC_NAME_NOT_JOINED',
                injection_result=result.get('consumer_verification'),answer_changed=result.get('answer_changed'),
                delta_nll=result.get('delta_nll'),ppl_ratio=result.get('ppl_ratio'),
                recovery_method='CLEAN_ROLLBACK' if result.get('same_instance_bitwise_restored') else 'UNPROVEN',
                criteria_version='historical_candidate_criteria_preserved',
                evidence=ref(p,'/daily/results/'+item['public_name'])))
        out.append(dict(item,recipe_observations=observations,
            role_trials_promoted=False,offline_prediction_status='SEE_SEPARATE_M1_RETROSPECTIVE_REPORT'))
    body=dict(schema='p3.variant-evidence-map.v1.1',base_catalogue=ref(path),entries=out,
        role_trial_policy='Separate role evidence cannot establish all recipes; no role trial is joined as a named-recipe pass.',
        prediction_agreement=None,prediction_agreement_reason='Reported by image/candidate/request cohort in p3-prediction-comparison-20261211.json; M4 must freeze before NPU.',
        qualification_granted=False)
    (DOC/'p3-variant-evidence-map-20261210.json').write_text(json.dumps(body,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(public_names=len(names),internal_variants=len(entries),catalogue_sha256=sha(path),
        named_recipe_observations=sum(len(x['recipe_observations']) for x in out))))

if __name__=='__main__':main()
