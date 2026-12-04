"""Source-only fixed-workload review; never substitutes for final NPU checks."""
import argparse,hashlib,json
from pathlib import Path


def prepare(prior_repo,provenance,output):
    prior_repo=Path(prior_repo).resolve();output=Path(output);output.mkdir(exist_ok=False)
    root=Path(__file__).resolve().parents[2];load=lambda p:json.loads(Path(p).read_bytes())
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def save(name,value):
        p=output/name;p.write_text(json.dumps(value,indent=2)+'\n');return dict(path=str(p.resolve()),sha256=sha(p))
    before_path=root/'experiments/q38_a2_full_20261201/release-9aaca29d-provenance.json'
    before=load(before_path);after=load(provenance)
    a,b=before['manifest']['files'],after['manifest']['files']
    changes=[dict(path=n,before=a.get(n),after=b.get(n)) for n in sorted(a.keys()|b.keys()) if a.get(n)!=b.get(n)]
    # Numerical mechanism bodies and Native libraries must remain exact.
    exceptions={'fault_injection/product_contract.py',
        'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/admission.py',
        'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/bootstrap.py',
        'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/kv_pages.py',
        'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py'}
    prefixes=('fault_injection/','native/','native_execution_strategy/','engineering_closure/',
        'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/')
    for row in changes:
        if row['path'].startswith(prefixes) and row['path'] not in exceptions:raise ValueError('UNREVIEWED_MECHANISM_DELTA:'+row['path'])
    for name,row in b.items():
        p=root/name
        if p.is_file() and sha(p)!=row['sha256']:raise ValueError('CURRENT_SOURCE_DIFFERS_FROM_CANDIDATE:'+name)
    transition=dict(status='SOURCE_REVIEW_ONLY_FRESH_49_REQUIRED',before_implementation_sha256=before['implementation_sha256'],
        after_implementation_sha256=after['implementation_sha256'],changes=changes,
        source_before=dict(path=str(before_path),sha256=sha(before_path)),source_after=dict(path=str(Path(provenance).resolve()),sha256=sha(provenance)),
        math_and_native_unchanged=True,qualification_granted=False,
        scope='Exact accepted profiles, prompts, named variants, TP2, serial requests except real B8 batch. No equivalence claim for unvalidated concurrent/large-range traffic.',
        behavior_changes=['MEASURED_RECOVERY separates automatic inference from inject/clean; final registration requires independent all-rank complete-logit/hidden restoration.',
          'Ordinary business requests use direct vLLM HTTP; persistent requests retain serialized host ingress and existing standard recovery.',
          'Prior authorization/range, trace attribution, display and CFE changes preserve these fixed-workload injection arithmetic and sites.',
          'Worker persistent migration remains disabled by approved fallback; no claim of equivalent failure timing or concurrent persistent support.'],
        required_dynamic_checks=['All 49 fresh cycles with exact deployment identity','Prior and final actual hit targets and behavior fingerprints','Core byte/resource recovery plus independent OFF/health restoration','Shared failure-boundary review'])
    transition_ref=save('transition.json',transition)
    directory=prior_repo/'experiments/q38_a2_full_20261201'
    accept={}
    for entry in load(directory/'P5-A1-49-inputs.json')['items']:
        p=prior_repo/entry['acceptance_bundle']/'acceptance-record.json';accept[load(p)['mechanism']]=(p,entry)
    rows=[]
    for item in load(directory/'P5-A1-49-final-bundle-index.json')['items']:
        name=item['mechanism'];bundle=prior_repo/item['bundle'];final=load(bundle/'final-record.json')
        chain=load(bundle/final['release_chain']['path']);p,entry=accept[name]
        if sha(p)!=chain['acceptance_record']['sha256']:raise ValueError('ACCEPTANCE_CHAIN_MISMATCH:'+name)
        semantics=load(bundle/chain['semantic_review']['path'])
        if semantics['status']!='UNCHANGED' or semantics['after_implementation_sha256']!=before['implementation_sha256']:
            raise ValueError('PRIOR_SEMANTICS_CHAIN_MISMATCH:'+name)
        if semantics['before_semantics_sha256']!=semantics['after_semantics_sha256']:raise ValueError('PRIOR_SEMANTICS_CHANGED')
        comparison=dict(schema='dcat.source.cumulative_review.v1',status='SOURCE_REVIEW_ONLY_NOT_RUNTIME_EQUIVALENCE',
            before_implementation_sha256=semantics['before_implementation_sha256'],after_implementation_sha256=after['implementation_sha256'],
            prior_comparison=load(bundle/semantics['source_comparison']['path']),b2_transition=transition,transition_original=transition_ref,
            qualification_granted=False)
        cp=save(str(len(rows))+'-comparison.json',comparison)
        s=dict(semantics);s.pop('source_comparison',None)
        s.update(after_implementation_sha256=after['implementation_sha256'],source_impact=cp,
            scope=transition['scope'],recovery_protocol_changed=True,requires_actual_rf_fingerprint=True,qualification_granted=False)
        sp=save(str(len(rows))+'-semantic.json',s)
        rows.append(dict(mechanism=name,acceptance_bundle=str(p.parent),before_environment=str(prior_repo/entry['environment']),
            semantic_review=sp['path'],source_comparison=cp['path']))
    if len(rows)!=49 or len({r['mechanism'] for r in rows})!=49:raise ValueError('EXACT_49_REQUIRED')
    save('index.json',dict(status='SOURCE_REVIEW_ONLY_NPU_PENDING',implementation_sha256=after['implementation_sha256'],items=rows,qualification_granted=False))
    return dict(status='SOURCE_REVIEW_ONLY_NPU_PENDING',count=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('prior-repo','provenance','output'):p.add_argument('--'+n,required=True)
    print(json.dumps(prepare(**vars(p.parse_args()))))
