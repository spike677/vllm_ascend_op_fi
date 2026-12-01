"""Independent, read-only review of natural alias write-loss evidence."""
import hashlib,json,pathlib,sys
from gates import schedule_signature
P=pathlib.Path(__file__).resolve().parent

def review(attempt):
 p=P/'evidence'/attempt/'evidence/report.json'
 r=json.loads(p.read_text(encoding='utf-8'));rows={x['stage']:x for x in r['runs']}
 issues=[];details=[]
 sig=lambda x:([(v['rank'],v['logits'],schedule_signature(v)) for v in x['ranks']],[(o['text'],o['token_ids']) for o in x['outputs']])
 for a,b in [('baseline','baseline_repeat'),('fault','fault_repeat'),('baseline','recovery'),('baseline','health')]:
  if a not in rows or b not in rows:issues.append('MISSING_'+a+'_'+b)
  elif sig(rows[a])!=sig(rows[b]):issues.append(a+'_DIFFERS_'+b)
 for stage,row in rows.items():
  if stage.startswith('warmup'):continue
  if sorted(x['rank'] for x in row['ranks'])!=[0,1]:issues.append(stage+'_RANKS')
  for rank in row['ranks']:
   events=rank.get('alias') or []
   if len(events)!=len(rank['schedule']):issues.append(stage+'_CALL_COVERAGE')
   changed=sum(e.get('changed_elements',0)>0 for e in events)
   details.append(dict(stage=stage,rank=rank['rank'],calls=len(events),expected_calls=len(rank['schedule']),changed=changed,changed_elements=sum(e.get('changed_elements',0) for e in events),nonfinite_base=sum(not e['finite'] for e in events)))
   for e in events:
    if e.get('site')!=r.get('alias_target'):issues.append(stage+'_SITE')
    if not all(e.get(k) is True for k in ('shared_storage','target_is_view','returned_view_same_storage','direct_consumer_same_storage','gate_device_read_completed','projection_reads_exact_produced_value','device_consumer_completed')):issues.append(stage+'_CHAIN')
    if e['gate_input_sha256']!=e['after_sha256'] or e['consumer_sha256']!=e['gate_result_sha256']:issues.append(stage+'_CONSUMER_BYTES')
    if rank['fault']:
     if not e.get('injection_enabled') or not e.get('unchanged_base_released_after_consumer') or e['before_sha256']!=e['after_sha256']:issues.append(stage+'_WRITE_LOSS')
    elif e.get('injection_enabled'):issues.append(stage+'_UNEXPECTED_INJECTION')
 return dict(attempt=attempt,report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),status=r['status'],passed=not issues,issues=sorted(set(issues)),details=details)
if __name__=='__main__':
 out=review(sys.argv[1]);(P/'evidence'/sys.argv[1]/'alias-review.json').write_text(json.dumps(out,indent=2),encoding='utf-8',newline='\n')
 print(json.dumps(out,indent=2))
