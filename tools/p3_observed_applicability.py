"""Current scoped implementation/validation status, separate from initial prediction."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
def read(p):return json.loads(p.read_bytes())
def ref(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def classify(predicted,image,architecture,role,observations,role_evidence):
    if predicted=='ENVIRONMENT_UNREGISTERED':return 'ENVIRONMENT_UNREGISTERED','NOT_EXECUTED'
    if architecture=='qwen4':return ('ADAPTER_REQUIRED' if predicted=='ADAPTER_REQUIRED' else 'IMPLEMENTATION_CANDIDATE'),'NOT_EXECUTED'
    gaps={'attention.new_key_all_layers','attention.rope','sampler.exponential_noise'}
    if image=='qwen4' and role in gaps:
        measured=bool(observations) or role_evidence is not None
        return 'ADAPTER_REQUIRED_FOR_SELECTED_ENTRY',('REFUSED_ON_SELECTED_DEPLOYMENT' if measured else 'UNVERIFIED_RECIPE_ADAPTER_REQUIRED')
    full=[x for x in observations if x.get('same_granularity',True)]
    isolated=[x for x in observations if x.get('test')=='isolated_site_supplement']
    if full:
        # Explicit cases stay separate: a passing isolated site must not erase
        # a failed simultaneous-all-target cohort.
        latest=full[-1]['result']
        if latest not in ('PASSED','INDEPENDENTLY_PASSED') and isolated and isolated[-1]['result']=='PASSED':
            return 'IMPLEMENTED_FOR_REVIEWED_BRANCH','SIMULTANEOUS_REFUSED_ISOLATED_SITES_PASSED'
        return 'IMPLEMENTED_FOR_REVIEWED_BRANCH',('NAMED_TEST_PASSED' if latest in ('PASSED','INDEPENDENTLY_PASSED') else 'NAMED_TEST_REFUSED')
    if role_evidence:return 'IMPLEMENTED_FOR_REVIEWED_BRANCH',('REPRESENTATIVE_RECIPE_DEVELOPMENT_PASS' if role_evidence['result']=='PASSED' else 'REPRESENTATIVE_RECIPE_REFUSED')
    return ('IMPLEMENTATION_CANDIDATE' if predicted=='CANDIDATE_SUPPORTED' else 'ADAPTER_REQUIRED'),'UNVERIFIED_RECIPE'

def main():
    pp=DOC/'p3-version-support-prediction-20261211.json';ep=DOC/'p3-variant-evidence-map-20261210.json';mp=DOC/'p3-m0-m1-milestone-20261211.json'
    predictions=read(pp);evidence=read(ep);milestone=read(mp)
    by_key={(v['public_name'],v['internal_name']):v for v in evidence['entries']}
    output=[]
    for deployment in predictions['entries']:
        image=deployment['image'];arch=deployment['architecture'];rows=[]
        roles=next((t['roles'] for t in milestone['role_tables'] if t['image']==image),[]) if arch=='qwen38' else []
        for p in deployment['variants']:
            observations=[x for x in by_key[p['public_name'],p['internal_name']]['recipe_observations'] if x['deployment']==image] if arch=='qwen38' else []
            exact=next((r for r in roles if r['internal_name']==p['internal_name'] and r['public_name']==p['public_name']),None)
            implementation,validation=classify(p['prediction'],image,arch,p['component_role'],observations,exact)
            rows.append(dict(row=p['row'],public_name=p['public_name'],internal_name=p['internal_name'],
                component_role=p['component_role'],fidelity=p['fidelity'],conditions=p['conditions'],
                original_prediction=p['prediction'],implementation_state=implementation,validation_state=validation,
                named_observations=observations,exact_representative_evidence=exact,qualification_granted=False))
        output.append(dict(image=image,image_digest=deployment['image_digest'],architecture=arch,
            deployment=deployment['deployment'],launch_conditions=deployment['launch_conditions'],variants=rows))
    record=dict(schema='p3.observed-applicability.v1',initial_prediction=ref(pp),evidence=ref(ep),milestone=ref(mp),entries=output,
        qualification_granted=False,notes=['Exact representative recipe results never qualify sibling variants.',
            'Qwen4 model was not run in M0; the qwen4 profile name selects the new image with original Qwen3.8.',
            'Historical failed cohorts remain; isolated-site supplements have a distinct scope.',
            'Implementation/adaptation gaps differ from absent objects and from unverified recipes.'])
    target=DOC/'p3-observed-applicability-20261211.json';target.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('Recorded',sum(len(x['variants']) for x in output),'scoped variant statuses')

if __name__=='__main__':main()
