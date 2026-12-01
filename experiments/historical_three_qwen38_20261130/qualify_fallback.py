"""Create a separate, auditable Batch logits fallback; never edit raw receipts."""
import hashlib,json,pathlib,sys
from audit_continuous import audit
from gates import batch_fallback_coverage
P=pathlib.Path(__file__).resolve().parent
reference,*attempts=sys.argv[1:]
assert reference in attempts
records=[];sources=[];selected=None
for attempt in attempts:
 assert attempt.isalnum()
 p=P/'evidence'/attempt/'evidence/report.json';raw=p.read_bytes();r=json.loads(raw)
 result=audit(attempt);assert result['passed'],result
 b=next(x for x in r['runs'] if x['stage']=='baseline')
 assert all(x['finite'] and x['hidden_finite'] for rr in b['ranks'] for x in rr['logits'])
 entry={k:r.get(k) for k in ('status','answer_anomaly_indices','repeat_exact','recovery_exact','counts_complete','level','corpus')}
 entry['mixed']=bool(b.get('id_mapping'));records.append(entry)
 sources.append({'attempt':attempt,'sha256':hashlib.sha256(raw).hexdigest(),**entry})
 if attempt==reference:selected=r
assert batch_fallback_coverage(records),'THREE_LEVELS_P1_P2_LONG_REQUIRED'
b=next(x for x in selected['runs'] if x['stage']=='baseline');f=next(x for x in selected['runs'] if x['stage']=='fault')
assert [[x['sha256'] for x in r['logits']] for r in b['ranks']]!=[[x['sha256'] for x in r['logits']] for r in f['ranks']]
selected.update(status='LOGITS_CHANGE_ONLY',logits_changed=True,qualification_kind='DERIVED_NOT_AN_ORIGINAL_RECEIPT',
 original_status='NO_FINAL_ANSWER_ANOMALY_IN_TESTED_CORPUS',fallback_sources=sources,
 fallback_meaning='No qualified answer anomaly in the tested three levels and batch compositions; this does not prove answer degradation.')
out=P/'qualification/batch-logits-20261201.json';out.parent.mkdir(exist_ok=True)
with out.open('x',encoding='utf-8',newline='\n') as stream:json.dump(selected,stream,indent=2)
print(json.dumps({'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))
