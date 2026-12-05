"""Finish the explicitly approved text-only migration after its live byte checks."""
import argparse,hashlib,json,re
from pathlib import Path

DOC=Path('docs/worker_core_v1/q38_a2_full_20261201')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_bytes())

def finish(admission,authority,output):
    authority,output=map(Path,(authority,output));gate=load(admission)
    if output.exists():raise ValueError('NEW_COMPLETION_RECORD_REQUIRED')
    registry=load(authority/'formal-registry.json');source=Path('.codex-tmp/b2/worker-single-authority');old=load(source/'formal-registry.json')
    if gate['status']!='TEXT_FORMAL_MIGRATION_VERIFIED' or gate['scope_decision']!='e1d5a92a-text-only-host-migration':raise ValueError('TEXT_REVIEW_REQUIRED')
    if len(gate['mechanisms'])!=36 or len(gate['windows'])!=1 or len(gate['deferred_profiles'])!=4:raise ValueError('EXACT_OWNER_SCOPE_REQUIRED')
    if set(gate['reviewed_migration']['representatives'])!={'18.api_half','external.row14_int8_token_post'}:raise ValueError('TWO_BITWISE_REPRESENTATIVES_REQUIRED')
    if registry['records']!=old['records'] or len(old['records'])!=49 or registry['technical_review']!=old['technical_review']:raise ValueError('SOURCE_L3_CHANGED')
    sr=authority/'migration-source-review.json';review=load(sr)
    if registry['transition']['review_sha256']!=sha(sr) or not review['worker_mechanisms_native_unchanged']:raise ValueError('EXACT_SOURCE_REVIEW_REQUIRED')
    if gate['registry_sha256']!=sha(authority/'formal-registry.json'):raise ValueError('LIVE_REGISTRY_CHANGED')
    completion=dict(status='REVIEWED_HOST_MIGRATION_PASSED',scope_decision=gate['scope_decision'],
        source_implementation_sha256=old['implementation_sha256'],target_implementation_sha256=registry['implementation_sha256'],
        formal_admission_sha256=sha(admission),target_registry_sha256=gate['registry_sha256'],
        source_authority=dict(path=str(source.resolve()),registry_sha256=sha(source/'formal-registry.json')),
        source_review_sha256=sha(sr),unchanged_source_l3_records=49,formal_text_entries=36,
        bitwise_representatives=gate['reviewed_migration']['representatives'],deferred_formal_profiles=gate['deferred_profiles'],
        latest_switched=False,screenshot_service_started=False)
    output.write_text(json.dumps(completion,indent=2)+'\n')
    paths=dict(plan='.codex-tmp/b2/cache-plan.json',cpu='experiments/q38_a2_full_20261201/cpu-1796464362775006800.json',
        install='.codex-tmp/b2/install-capability-cache-v2.json',queue=str(DOC/'b2-worker-registration-queue-20261205.json'),
        provenance=str(DOC/'b2-cache-candidate-provenance-20261205.json'),comparison=str(DOC/'b2-cache-shared-byte-comparison-20261205.json'),migration=str(output))
    cpu=load(paths['cpu']);counts=json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})',cpu['output'])[1])
    if cpu['exit_code'] or counts['failures'] or counts['errors'] or not load(paths['install'])['passed']:raise ValueError('CPU_INSTALL_REQUIRED')
    gates=dict(status='READY_FOR_ZIP_INDEPENDENT_REVIEW',full_cpu_counts=counts,full_cpu_modules=cpu['modules'],**{k:dict(path=v,sha256=sha(v)) for k,v in paths.items()})
    (DOC/'b2-cache-candidate-gates-20261205.json').write_text(json.dumps(gates,indent=2)+'\n')
    return completion

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('admission','authority','output'):p.add_argument('--'+n,required=True)
    print(json.dumps(finish(**vars(p.parse_args()))))
