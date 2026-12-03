"""Compose prior reviewed source evidence with the R7 admission-only delta.

This is source review preparation, never a replacement for fresh NPU results.
The final release-chain gate must still compare all actual fingerprints.
"""
import argparse,hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def prepare(transition_path=None,suffix=''):
    transition_path=Path(transition_path).resolve() if transition_path else HERE/'R6-R7-authorization-transition.json'
    transition=load(transition_path)
    if transition['status']!='REVIEWED_AUTHORIZATION_AND_POLICY_ONLY' or not transition['native_unchanged']:
        raise ValueError('R7_APPROVED_SOURCE_REVIEW_REQUIRED')
    old={i['mechanism']:i for i in load(HERE/'P5-A1-49-final-bundle-index.json')['items']}
    semantic_index=load(HERE/'RF-semantic-review-index-r6.json')['items']
    output=HERE/('evidence/R7-semantic-reviews'+suffix);output.mkdir(exist_ok=False)
    items=[]
    for index,entry in enumerate(load(HERE/'P5-A1-49-inputs.json')['items']):
        acceptance=load(REPO/entry['acceptance_bundle']/'acceptance-record.json')
        name=acceptance['mechanism'];bundle=REPO/old[name]['bundle']
        final=load(bundle/'final-record.json');chain=load(bundle/final['release_chain']['path'])
        semantics=load(bundle/chain['semantic_review']['path'])
        prior_comparison=load(bundle/semantics['source_comparison']['path'])
        if semantics['mechanism']!=name or semantics['before_implementation_sha256']!=acceptance['implementation_sha256']:
            candidates=[load(REPO/s['path']) for s in semantic_index if s['mechanism']==name]
            semantics=next(s for s in candidates if s['before_implementation_sha256']==acceptance['implementation_sha256'])
        if (semantics['status']!='UNCHANGED' or semantics['after_implementation_sha256']!=transition['before_implementation_sha256']
                or semantics['before_semantics_sha256']!=semantics['after_semantics_sha256']):
            raise ValueError('R7_PRIOR_REVIEW_CHAIN_INCOMPLETE:'+name)
        comparison=dict(schema='dcat.source.cumulative_review.v1',status='SOURCE_REVIEW_ONLY_NOT_RUNTIME_EQUIVALENCE',
            before_implementation_sha256=acceptance['implementation_sha256'],
            after_implementation_sha256=transition['after_implementation_sha256'],
            prior_comparison=prior_comparison,r6_r7_transition=transition,
            transition_original=dict(path=str(transition_path.relative_to(REPO)),sha256=sha(transition_path)),
            qualification_granted=False)
        cp=output/(str(index)+'-comparison.json');write(cp,comparison)
        s=dict(semantics);s.pop('source_comparison',None)
        s.update(after_implementation_sha256=transition['after_implementation_sha256'],
            source_impact=dict(path=str(cp.relative_to(REPO)),sha256=sha(cp)),
            scope='Same fixed test workload: normal site, arithmetic, parameters and trigger unchanged. Formal admission/range policy and attribution reporting are reviewed separately; fresh per-mechanism NPU comparison remains mandatory.',
            qualification_granted=False,requires_actual_rf_fingerprint=True)
        sp=output/(str(index)+'-semantic.json');write(sp,s)
        items.append(dict(mechanism=name,acceptance_bundle=entry['acceptance_bundle'],before_environment=entry['environment'],
            semantic_review=str(sp.relative_to(REPO)),source_comparison=str(cp.relative_to(REPO))))
    if len(items)!=49 or len({i['mechanism'] for i in items})!=49:raise ValueError('R7_ALL_49_REQUIRED')
    result=dict(status='SOURCE_REVIEW_ONLY_NPU_PENDING',implementation_sha256=transition['after_implementation_sha256'],qualification_granted=False,items=items)
    write(HERE/('R7-semantic-review-index'+suffix+'.json'),result)
    return dict(status=result['status'],count=len(items))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--transition');p.add_argument('--suffix',default='');a=p.parse_args()
    print(json.dumps(prepare(a.transition,a.suffix)))
