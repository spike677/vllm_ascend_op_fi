"""Source-only review for the configure deadline; dynamic equivalence stays required."""
import argparse,hashlib,json
from pathlib import Path


def prepare(before,after,semantics,output):
    before,after,semantics,output=map(Path,(before,after,semantics,output))
    load=lambda p:json.loads(p.read_bytes())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    old,new,index=map(load,(before,after,semantics))
    if index['implementation_sha256']!=old['implementation_sha256']:raise ValueError('TRANSITION_SOURCE_INDEX_MISMATCH')
    a,b=old['manifest']['files'],new['manifest']['files']
    changes=[n for n in sorted(a.keys()|b.keys()) if a.get(n)!=b.get(n)]
    cache_files=['dcatpfi_tools/capability_cache.py','dcatpfi_tools/display_renderer.py','dcatpfi_tools/reference_host/session.py','dcatpfi_tools/scheduler_control.py','dcatpfi_tools/serving.py','dcatpfi_tools/serving_start.py']
    if changes not in (['dcatpfi_tools/serving_start.py'],cache_files) or old['manifest']['native']!=new['manifest']['native']:
        raise ValueError('ONLY_OWNER_APPROVED_HOST_DEADLINE_AND_CACHE_DELTA_ALLOWED')
    if output.exists():raise ValueError('NEW_TRANSITION_REVIEW_DIRECTORY_REQUIRED')
    output.mkdir(parents=True)
    def save(name,value):
        p=output/name;p.write_text(json.dumps(value,indent=2)+'\n');return dict(path=str(p.resolve()),sha256=sha(p))
    transition=dict(status='SOURCE_REVIEWED_DYNAMIC_EQUIVALENCE_PENDING',before_implementation_sha256=old['implementation_sha256'],
        after_implementation_sha256=new['implementation_sha256'],source_before=dict(path=str(before.resolve()),sha256=sha(before)),
        source_after=dict(path=str(after.resolve()),sha256=sha(after)),changed_files=changes,
        file_deltas={n:dict(before=a.get(n),after=b.get(n)) for n in changes},worker_mechanisms_native_unchanged=True,
        change='Configure deadline 120 to 600 seconds; instance-bound static display capability cache; owner-approved host-owned pause recovery only with no-write/restoration proof; explicit isolation and safe-refusal display. Worker, mechanisms and Native unchanged.',
        required=['Owner revision e1d5a92a: one text profile, 36 live entries, two list calls, ordinary18 and persistent14 exact bitwise equivalence to source0495',
                  'B8, 8K, vision and communication formal startup deferred to screenshot execution; source49 L3 retained'],qualification_granted=False)
    ref=save('source-review.json',transition);rows=[]
    for i,item in enumerate(index['items']):
        s=load(Path(item['semantic_review']));prior=load(Path(item['source_comparison']))
        if s['after_implementation_sha256']!=old['implementation_sha256']:raise ValueError('PRIOR_SEMANTICS_IDENTITY_MISMATCH')
        comparison=dict(status='SOURCE_REVIEW_ONLY_NOT_RUNTIME_EQUIVALENCE',prior_comparison=prior,
            before_implementation_sha256=s['before_implementation_sha256'],after_implementation_sha256=new['implementation_sha256'],
            deadline_transition=ref,qualification_granted=False)
        cp=save(str(i)+'-comparison.json',comparison)
        s.update(after_implementation_sha256=new['implementation_sha256'],source_impact=cp,qualification_granted=False)
        sp=save(str(i)+'-semantic.json',s)
        rows.append(dict(item,semantic_review=sp['path'],source_comparison=cp['path']))
    save('index.json',dict(status='SOURCE_REVIEW_ONLY_NPU_PENDING',implementation_sha256=new['implementation_sha256'],items=rows,qualification_granted=False))
    return dict(status=transition['status'],changes=changes,items=len(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('before','after','semantics','output'):p.add_argument('--'+n,required=True)
    print(json.dumps(prepare(**vars(p.parse_args()))))
