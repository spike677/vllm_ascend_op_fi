"""Report observed progress, keeping candidates and evidence granularity separate."""
import collections
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
def read(p):return json.loads(p.read_bytes())
def reference(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
    candidate_path=DOC/'p3-r8f-candidate-20261211.json'
    if not candidate_path.exists():candidate_path=DOC/'p3-r8e-candidate-20261211.json'
    if not candidate_path.exists():candidate_path=DOC/'p3-r8d-candidate-20261210.json'
    candidate=read(candidate_path)
    state=read(DOC/'p3-live-state-20261210.json');windows=[]
    for name,item in sorted(state['windows'].items(),key=lambda x:int(x[0][1:])):
        s=item['state'];record=dict(window=name,**{k:s.get(k) for k in
            ('candidate','source_manifest_sha256','profile','group','status','phase','item',
             'window_closed','isolation_removed','elapsed_seconds','first_error')})
        record['is_active_candidate']=s['source_manifest_sha256']==candidate['source_manifest_sha256']
        paths=list(DOC.glob('p3-'+name+'-independent-review-*.json'))
        if not paths:paths=list(DOC.glob('p3-'+name+'-role-review-*.json'))
        assert len(paths)<=1,'AMBIGUOUS_REVIEW:'+name
        record['independent_review_pending']=not paths
        if paths:
            p=paths[0];review=read(p);assert review['source_manifest_sha256']==s['source_manifest_sha256']
            role_block=review.get('roles',{})
            rows=role_block if isinstance(role_block,list) else role_block.get('results',[])
            record.update(independent_review=reference(p),
                coverage_kind=role_block.get('coverage_kind','ROLE_REPRESENTATIVES') if isinstance(role_block,dict) else 'ROLE_REPRESENTATIVES',
                role_counts=dict(collections.Counter(r['status'] for r in rows)),
                role_results=[{k:r.get(k) for k in ('role','public_name','internal_name','status','code','recovery_method','recovery_mode')} for r in rows])
            if 'daily' in review:record['named_daily_results']={n:r['status'] for n,r in review['daily'].get('results',{}).items()}
        windows.append(record)
    result=dict(schema='p3.current-progress.v2',updated_at=state['updated_at'],
        candidate=candidate['candidate'],source_manifest_sha256=candidate['source_manifest_sha256'],
        candidate_evidence=reference(candidate_path),windows=windows,qualification_granted=False,
        policy='Execution status, independently reviewed pass, role representative and named variant remain separate. Historical identities are retained.',
        pending=['Finish and independently review '+w['window'] for w in windows if not w['window_closed']],
        candidate_npu_status=candidate.get('npu_status'),
        version_adapter_backlog=['New-image actual KV before-free barrier',
            'New-image fused position/RoPE entry','V2 categorical noise adapter'])
    target=DOC/'p3-current-progress-20261210.json';target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    index_path=DOC/'current-evidence-index.json';index=read(index_path)
    for p in (candidate_path,target):index['sources'][p.name]=reference(p)['sha256']
    index.update(p3_active_candidate=candidate_path.name,p3_execution_progress=target.name)
    index_path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(candidate=result['candidate'],windows=len(windows),latest=windows[-1] if windows else None)))
if __name__=='__main__':main()
