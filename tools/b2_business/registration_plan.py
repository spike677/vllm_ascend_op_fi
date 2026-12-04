"""Order all 49 new-identity runs; prior registry is a scope, never a PASS."""
import argparse,hashlib,json
from pathlib import Path

def build(registry,provenance,output):
    registry,provenance,output=map(Path,(registry,provenance,output))
    prior=json.loads(registry.read_bytes());candidate=json.loads(provenance.read_bytes())
    from dcatpfi_tools.serving_config import persistent_names
    persistent=persistent_names()
    native={'20.buffer_substitute','26.fia_destination','41.tail_column','external.row38_hccl_int8'}
    seen=set();items=[]
    for record in prior['records']:
        old=record['l3'];name=old['mechanism'];env=record['environment'];profile=env['profile']
        if name in seen:raise ValueError('DUPLICATE_MECHANISM')
        seen.add(name)
        group=('persistent' if name in persistent else 'native' if name in native else
               'B8' if profile=='text_1024_batch8_tokens4' else '8K' if profile=='text_8192_tokens4' else
               'visual' if profile=='vision_deterministic_64_tokens4' else
               'communication' if profile=='text_1024_tokens16' else 'ordinary')
        items.append(dict(mechanism=name,profile=profile,group=group,status='PENDING_NEW_IDENTITY_RUN',
            transport='HOST_UNIX_PROXY' if name in persistent else 'DIRECT_VLLM_HTTP',
            required_deployment_parameters=env['deployment_parameters'],validated_range=env['range'],
            prior_acceptance_implementation_sha256=old['implementation_sha256'],
            prior_targets_for_comparison=old['resolved_targets'],cycles=1,
            measurement_required=True,qualification_granted=False))
    if len(items)!=49:raise ValueError('EXACT_49_SCOPE_REQUIRED')
    order=['persistent','native','B8','8K','visual','communication','ordinary']
    items.sort(key=lambda r:(order.index(r['group']),r['profile'],r['mechanism']))
    result=dict(schema='dcat.b2.registration.execution_plan.v1',status='PLAN_NOT_EVIDENCE',
        source_commit=candidate['source_commit'],implementation_sha256=candidate['implementation_sha256'],
        runtime_sha256=candidate['runtime_sha256'],prior_registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),
        prerequisites='ALL_STAGE4_SHARED_PATHS_PASS; FINAL_IDENTITY_UNCHANGED',items=items,
        counts={g:sum(r['group']==g for r in items) for g in order},
        warnings=['Stage4 large-service settings are not the exact registration profile.',
                  'No prior result is relabelled. Every item requires its own current-identity run.',
                  'A product change restarts all 49. Tool-only fixes preserve proven product identity.'])
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    return dict(counts=result['counts'],status=result['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('registry','provenance','output'):p.add_argument('--'+name,required=True)
    print(json.dumps(build(**vars(p.parse_args()))))
