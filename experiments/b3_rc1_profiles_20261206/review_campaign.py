"""Independent file/SHA and per-rank review of completed campaign phases."""
import hashlib,json
from pathlib import Path
import sys


def read(path):return json.loads(path.read_bytes())


def summarize(root):
    root=Path(root);state=read(root/'campaign-state.json');plan=read(root/'campaign-plan.json')
    out=dict(candidate=plan['candidate'],source_manifest_sha256=plan['source_manifest_sha256'],
             qualification_granted=False,items=[],window_state=read(root/'window-state.json'))
    for item in state['items']:
        row={k:item[k] for k in ('public_name','internal_name','profile','status')}
        row['phases']={}
        for phase,info in item['phases'].items():
            output=Path(info['output']);path=output/item['internal_name'].replace('.','_')
            value=dict(status=info['status'],seconds=info['seconds'],reason=info.get('reason'))
            if info['status']=='PASSED':
                review=read(path/'review.json')
                assert review['status']=='PASSED' and review['source_manifest_sha256']==plan['source_manifest_sha256']
                # Reuse the frozen checkpoint's exact file inventory, not a new
                # filename search that could silently omit a required original.
                sys.path.insert(0,str(root/'tools-r3'))
                from queue_policy import Checkpoints
                Checkpoints(output,plan['source_manifest_sha256'],plan['members']).verify_completed()
                query=read(path/'query.json')['response']
                value.update(review_sha256=hashlib.sha256((path/'review.json').read_bytes()).hexdigest(),
                    counts=[dict(rank=r['rank'],applied=sum(t['applied'] for t in r['value']['targets']),
                                 consumed=sum(t['consumed'] for t in r['value']['targets']),
                                 failed=sum(t['failed'] for t in r['value']['targets'])) for r in query['ranks']],
                    inject_seconds=read(path/'inject.json')['seconds'],clean_seconds=read(path/'clean.json')['seconds'],
                    audit=review['audit'])
                if phase=='full':
                    value.update(answer_changed=sum(c['answer_changed'] for c in review['checks']),
                                 nonfinite=sum(c['nonfinite'] for c in review['checks']),
                                 requests=len(review['checks']),full_logits_exact_restoration=all(c['restored'] for c in review['checks']))
                    for label in ('baseline','restored'):
                        rows=read(path/label/'summary.json')
                        assert all(sorted(h['rank'] for h in r['hashes'])==plan['members'] for r in rows)
                    frame=path/'fault/batch-frame-review.json'
                    if frame.exists():value['batch_frames']=read(frame)
                else:
                    value.update(measurement_enabled=review['measurement_enabled'],
                        answer_changes=review['finite_answer_changes'],nonfinite=review['nonfinite_fault_requests'],
                        exact_answer_restore=review['answer_recovery_exact'],full_logits_recovery_verified=False,
                        fault_tokens_per_second=review['fault']['tokens_per_second'])
            row['phases'][phase]=value
        out['items'].append(row)
    out['screenshot_ready']=[i['public_name'] for i in out['items'] if i['status']=='PASSED' and
                             set(i['phases'])=={'full','daily'} and all(p['status']=='PASSED' for p in i['phases'].values())]
    return out


if __name__=='__main__':print(json.dumps(summarize(sys.argv[1]),ensure_ascii=False))
