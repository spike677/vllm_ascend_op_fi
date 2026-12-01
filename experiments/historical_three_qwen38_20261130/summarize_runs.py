"""Build the new-run index from immutable fetched receipts."""
import hashlib,json,pathlib
P=pathlib.Path(__file__).resolve().parent
out=[]
for root in sorted((p for p in (P/'evidence').glob('g[0-9]*') if p.is_dir() and p.name[1:].isdigit()),key=lambda p:int(p.name[1:])):
 if not root.is_dir():continue
 row={'attempt':root.name}
 for name in ('exit.json','source-manifest.json'):
  f=root/name
  if f.exists():row[name[:-5]]=json.loads(f.read_text())
 f=root/'evidence/report.json'
 if f.exists():
  r=json.loads(f.read_text());row.update(report_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),status=r['status'],error=r.get('error'),level=r.get('level'),alias_target=r.get('alias_target'),inference_seconds=sum(x['seconds'] for x in r['runs']),msprobe_started=r.get('msprobe_started'),observer_transparent=r.get('observer_transparent'),repeat_exact=r.get('repeat_exact'),recovery_exact=r.get('recovery_exact'),counts_complete=r.get('counts_complete'),answer_anomaly_indices=r.get('answer_anomaly_indices'))
  row['stages']=[{'stage':x['stage'],'seconds':x['seconds'],'correct':x['correct'],'lengths':[len(y['token_ids']) for y in x['outputs']], 'ranks':[{'rank':rr['rank'],'first_logits':rr.get('first_logits'),'continuous':rr.get('continuous'),'alias_calls':len(rr.get('alias') or []),'finite':all(t['finite'] and t['hidden_finite'] for t in rr['logits'])} for rr in x['ranks']]} for x in r['runs']]
 if row.get('status')=='STARTED' and 'exit' in row:
  row['receipt_status']=row['status'];row['status']='EXITED_WITHOUT_COMPLETION'
 if row.get('exit',{}).get('not_launched'):row['status']='NOT_LAUNCHED_DEVICE_CONFLICT'
 out.append(row)
(P/'g-series-summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8',newline='\n')
print(json.dumps([{'attempt':r['attempt'],'status':r.get('status',r.get('exit',{}))} for r in out],indent=2))
