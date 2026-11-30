"""Offline evidence summary; no qualification or capture side effects."""
import hashlib,json,pathlib
from review import review

root=pathlib.Path(__file__).parent
summary={'msprobe_started':False,'experiments':[]}
for attempt in ('a2','a3','c1','c2'):
    p=root/'evidence'/attempt/'evidence/report.json'
    if not p.exists():continue
    report=json.loads(p.read_text());gate=review(report,allow_logits_fallback=attempt.startswith('c'))
    summary['msprobe_started']=summary['msprobe_started'] or report.get('msprobe_started',False)
    runs={r['stage']:r for r in report['runs']}
    entry={'attempt':attempt,'report_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'status':report['status'],'gate':gate,
           'inference_seconds':sum(r['seconds'] for r in report['runs']),
           'warmup_rounds':len([s for s in runs if s.startswith('warmup')]),
           'observer_transparent':report.get('observer_transparent')}
    if all(k in runs for k in ('baseline','fault','fault_repeat','recovery')):
        b=runs['baseline'];f=runs['fault']
        entry.update(baseline_correct=sum(b['correct']),fault_correct=sum(f['correct']),
            final_text_equal=[x['text']==y['text'] for x,y in zip(b['outputs'],f['outputs'])],
            fault_ranks=[{'rank':r['rank'],'native':(r.get('hit') or {}).get('native'),
                'qmm_output_changed':(r.get('hit') or {}).get('qmm_output_sha256')!=(b['ranks'][i].get('hit') or {}).get('qmm_output_sha256'),
                'logits_changed_steps':sum(x['sha256']!=y['sha256'] for x,y in zip(b['ranks'][i]['logits'],r['logits'])),
                'first_logits':r.get('first_logits')} for i,r in enumerate(f['ranks'])],
            recovery_exact=report.get('recovery_exact'))
    review_path=p.parent.parent/'review.json'
    if not review_path.exists():review_path.write_bytes((json.dumps(gate,indent=2)+'\n').encode())
    summary['experiments'].append(entry)
(root/'result-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
