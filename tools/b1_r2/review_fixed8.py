"""Offline review of independent fixed-eight rehearsal originals."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def review(directory, evidence):
    directory, evidence = Path(directory), Path(evidence)
    plan=read(directory/'plan.json')
    manifest=read(directory/'questions.json')
    assert len(manifest['questions']) == 8
    assert hashlib.sha256((directory/'questions.json').read_bytes()).hexdigest() == plan['manifest_sha256']
    files=0
    for line in (directory/'SHA256SUMS.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line);path=directory/row['path']
        assert path.resolve().is_relative_to(directory.resolve())
        raw=path.read_bytes()
        assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
        files+=1
    first,second,fault,health=[read(directory/(name+'.json')) for name in ('baseline1','baseline2','fault','health')]
    selected=[q['id'] for q in plan['questions'][:plan['selected']]]
    assert sorted(first)==sorted(second)==sorted(selected)
    stable=[key for key in selected if first[key]==second[key]]
    assert stable and sorted(fault)==sorted(health)==sorted(stable)
    assert all(health[key]==first[key] for key in stable)
    changed=[key for key in stable if fault[key]['text']!=first[key]['text']]
    audit=read(directory/'audit.json')['ranks']
    assert sorted(r['rank'] for r in audit)==[0,1]
    assert all(r[k]==0 for r in audit for k in ('leases','owners','bindings','wrappers'))
    effect=read(directory/'effect-report.json')
    assert effect['exit_code']==0
    result=effect['result'];ref=result['control_evidence'];trace_path=evidence/'normal'/ref['path']
    assert trace_path.resolve().is_relative_to(evidence.resolve())
    raw=trace_path.read_bytes();assert len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256']
    trace=json.loads(raw)
    def fp(phase):
        return {w['rank']:dict(hidden=w['phase']['hidden'],logits={
            (x['logical_request'],x['position']):x.get('sha256') or x['statistics']['fault_sha256']
            for x in w['phase']['logits']}) for w in trace['phases'][phase]}
    baseline=fp('baseline')
    assert sorted(baseline)==[0,1]
    assert all(baseline==fp(p) for p in ('repeat1','off','health'))
    assert all(w['cleanup_complete'] and not w['hook_removal_errors'] for w in trace['workers'])
    return dict(status='PASSED',directory=str(directory),mechanism=plan['mechanism'],
                files_verified=files,question_manifest_sha256=plan['manifest_sha256'],selected=selected,
                deterministic=stable,changed_answers=changed,health_exact=True,
                hidden_and_logits_exact=True,audit_zero=True,effect_summary=result['summary'],
                control_trace_sha256=ref['sha256'],qualification_granted=False)


if __name__=='__main__':
    import sys
    print(json.dumps(review(sys.argv[1],sys.argv[2]),ensure_ascii=False,indent=2))
