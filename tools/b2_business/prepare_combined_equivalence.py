"""Prepare read-only source references and a reviewed control-policy migration."""
import argparse,copy,hashlib,json
from pathlib import Path
from phase_equivalence import fingerprint
from admission_demo import REPRESENTATIVES

load=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(authority,provenance,source_review,output):
    authority,provenance,source_review,output=map(Path,(authority,provenance,source_review,output))
    if output.exists():raise ValueError('NEW_COMBINED_INPUT_DIRECTORY_REQUIRED')
    old=load(authority/'formal-registry.json');new=load(provenance);review=load(source_review)
    allowed=[['dcatpfi_tools/serving_start.py'],['dcatpfi_tools/capability_cache.py','dcatpfi_tools/display_renderer.py','dcatpfi_tools/reference_host/session.py','dcatpfi_tools/scheduler_control.py','dcatpfi_tools/serving.py','dcatpfi_tools/serving_start.py']]
    if review['changed_files'] not in allowed or not review['worker_mechanisms_native_unchanged']:
        raise ValueError('EXACT_REVIEWED_HOST_DEADLINE_CHANGE_REQUIRED')
    if review['before_implementation_sha256']!=old['implementation_sha256'] or review['after_implementation_sha256']!=new['implementation_sha256']:
        raise ValueError('MIGRATION_SOURCE_TARGET_MISMATCH')
    if len(old['records'])!=49:raise ValueError('COMPLETE_SOURCE_49_REQUIRED')
    output.mkdir(parents=True)
    review.update(status='REVIEWED_AUTHORIZATION_AND_POLICY_ONLY',
        release_status='CANDIDATE_ONLY_COMBINED_LIVE_EQUIVALENCE_AND_ADMISSION_PENDING',
        rationale='Owner-approved host configure deadline, static display capability cache, owned scheduler pause recovery after proven-safe refusal, and failure display. Worker, mechanisms and Native unchanged. Prior complete 49 L3 identities retained; same text scope must verify packaged measurement and repeated row14 refusal followed by a business request.',
        qualification_granted=False,source_registry=dict(path=str((authority/'formal-registry.json').resolve()),sha256=sha(authority/'formal-registry.json')))
    rp=output/'migration-source-review.json';rp.write_text(json.dumps(review,indent=2)+'\n')
    migrated=copy.deepcopy(old);migrated.update(runtime_sha256=new['runtime_sha256'],implementation_sha256=new['implementation_sha256'])
    migrated['transition']=dict(reviewed=True,source_implementation_sha256=old['implementation_sha256'],
        target_implementation_sha256=new['implementation_sha256'],review_sha256=sha(rp))
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    validate(migrated)
    if migrated['records']!=old['records'] or migrated['technical_review']!=old['technical_review']:
        raise ValueError('SOURCE_L3_OR_TECHNICAL_TEMPLATE_CHANGED')
    (output/'formal-registry.json').write_text(json.dumps(migrated,indent=2)+'\n')
    expected={};docs=Path('docs/worker_core_v1/q38_a2_full_20261201')
    from dcatpfi_tools.service_baseline import original,expand
    from dcatpfi_effect.comparison import historical_four_view,exact_validation
    representatives={'18.api_half','external.row14_int8_token_post'}
    for path in sorted(docs.glob('b2-worker-group-*-review-20261205.json')):
        group=load(path)
        if group['status']!='B2_FINAL_CHAINS_VERIFIED' or group['implementation_sha256']!=old['implementation_sha256']:raise ValueError('SOURCE_GROUP_NOT_VERIFIED')
        for item in group['items']:
            name=item['mechanism']
            if name not in representatives:continue
            if name in expected:raise ValueError('DUPLICATE_REFERENCE')
            base=Path(item['bundle']);record=original(item['result']['record'],base)
            chain=original(record['release_chain'],base);cycle=original(chain['final_cycle'],base);expanded=expand(cycle,base)
            view=historical_four_view(expanded)
            if exact_validation(view,view)['status']!='EXACT_MATCH':raise ValueError('SOURCE_COMPARISON_INCOMPLETE')
            expected[name]=dict(record=expanded,source=dict(group_review=dict(path=str(path.resolve()),sha256=sha(path)),cycle=chain['final_cycle'],implementation_sha256=old['implementation_sha256'],bundle=str(base)))
    if set(expected)!=representatives:raise ValueError('TWO_EXACT_REFERENCES_REQUIRED')
    (output/'measurement-expected.json').write_text(json.dumps(expected,indent=2)+'\n')
    return dict(status='COMBINED_CANDIDATE_INPUTS_READY_NOT_RELEASED',references=len(expected),
                registry_sha256=sha(output/'formal-registry.json'),source_l3_unchanged=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('authority','provenance','source-review','output'):p.add_argument('--'+n,required=True)
    print(json.dumps(prepare(**vars(p.parse_args()))))
