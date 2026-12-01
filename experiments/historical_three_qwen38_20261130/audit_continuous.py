"""Read-only review of fetched continuous experiments; emit derived JSON."""
import gzip,hashlib,json,pathlib,sys
from collections import Counter
from gates import schedule_signature,eligible_quant_step
P=pathlib.Path(__file__).resolve().parent

def audit(attempt):
 root=P/'evidence'/attempt
 raw=(root/'evidence/report.json').read_bytes();r=json.loads(raw)
 rows={x['stage']:x for x in r['runs']};issues=[];details=[]
 for phase in ('baseline','baseline_repeat','fault','fault_repeat','recovery','health'):
  if phase not in rows:issues.append('MISSING_'+phase)
 def sig(x):
  return [(y['rank'],y['logits'],schedule_signature(y)) for y in x['ranks']],[(o['text'],o['token_ids']) for o in x['outputs']]
 if not issues:
  for a,b in [('baseline','baseline_repeat'),('fault','fault_repeat'),('baseline','recovery'),('baseline','health')]:
   if sig(rows[a])!=sig(rows[b]):issues.append(a+'_DIFFERS_'+b)
 for phase,row in rows.items():
  for rank in row['ranks']:
   mixed=[i for i,s in enumerate(rank['schedule']) if any(c<p for c,p in zip(s['computed'],s['lengths'])) and any(c>=p for c,p in zip(s['computed'],s['lengths']))]
   item={'stage':phase,'rank':rank['rank'],'mixed_prefill_decode_steps':mixed}
   mapping=row.get('id_mapping')
   if mapping:
    observed={i for s in rank['schedule'] for i in s['ids']}
    if observed!={m['internal'] for m in mapping}:issues.append(phase+'_INTERNAL_ID_JOIN')
    if [m['external'] for m in mapping]!=[o['request_id'] for o in row['outputs']]:issues.append(phase+'_EXTERNAL_ID_JOIN')
   c=rank.get('continuous')
   if c:
    f=root/'evidence'/c['path']
    if hashlib.sha256(f.read_bytes()).hexdigest()!=c['sha256']:issues.append(phase+'_LEDGER_SHA')
    events=[json.loads(x) for x in gzip.open(f,'rt')]
    hits=[e for e in events if 'native' in e]
    item['native_calls']=len(hits)
    sites=next((x.get('continuous_sites') for x in r['install'] if x['rank']==rank['rank']),None)
    if sites and not phase.startswith('warmup'):
     expected=sum(eligible_quant_step(r['level'],s) for s in rank['schedule'])*len(sites)
     item['expected_calls_from_scheduler_and_sites']=expected
     if expected!=len(hits):issues.append(phase+'_CALL_COVERAGE')
     row_key=lambda s:json.dumps({k:s.get(k) for k in ('ids','counts','computed','lengths','prompts')},sort_keys=True)
     expected_calls=Counter((site,row_key(step)) for step in rank['schedule'] if eligible_quant_step(r['level'],step) for site in sites)
     actual_calls=Counter((event['site'],row_key(event['rows'])) for event in hits)
     item['per_site_scheduler_join_exact']=actual_calls==expected_calls
     item['calls_by_site']=dict(sorted(Counter(e['site'] for e in hits).items()))
     if actual_calls!=expected_calls:issues.append(phase+'_SITE_SCHEDULER_COVERAGE')
    if len(hits)!=c['eligible'] or len(hits)!=c['qmm_consumed'] or c['failed']:issues.append(phase+'_COUNT')
    for e in hits:
     q=e['actual_qmm'];n=e['native']
     if len(q)!=1 or q[0]['qmm_result_sha256']!=e['qmm_output_sha256']:issues.append(phase+'_CONSUMER')
     if n['prepare_hits']!=1 or n['execute_hits']!=1 or n['fault_executions']!=int(rank['fault']) or n['prepare_errors'] or n['execution_errors']:issues.append(phase+'_NATIVE')
   details.append(item)
 return {'attempt':attempt,'source_report_sha256':hashlib.sha256(raw).hexdigest(),'status':r['status'],'passed':not issues,'issues':sorted(set(issues)),'details':details}
if __name__=='__main__':
 out=[audit(a) for a in sys.argv[1:]]
 (P/'evidence/continuous-audit.json').write_text(json.dumps(out,indent=2))
 print(json.dumps([{k:v for k,v in x.items() if k!='details'} for x in out],indent=2))
