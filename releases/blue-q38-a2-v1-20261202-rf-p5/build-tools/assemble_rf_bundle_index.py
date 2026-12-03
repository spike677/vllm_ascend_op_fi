from pathlib import Path
import json,hashlib
from final_release_bundle import representative
from dcatpfi_tools.records import verify_evidence
b=Path('experiments/q38_a2_full_20261201')
def load(p):return json.loads(Path(p).read_bytes())
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def ref(p):return dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
plan=load(b/'RF-48-plan-r6.json');impl=plan['final_implementation_sha256']
stems=['RF-pilot-kv','RF-pilot18','RF-pilot-external']+['RF-text-'+str(i).zfill(2) for i in range(1,33)]+['RF-batch','RF-rope8k']+['RF-vision-'+str(i).zfill(2) for i in range(1,5)]+['RF-comm']
assert len(stems)==42
items={}
for stem in stems:
 review=b/(stem+'-chain-review.json');v=load(review);assert v['status']=='FINAL_RELEASE_CHAIN_VERIFIED'
 folder=b/('evidence/'+stem+'-final-bundle');record=load(folder/'final-record.json')
 assert record['mechanism']==v['mechanism'] and record['implementation_sha256']==impl and record['mechanism'] not in items
 result=verify_evidence(record,folder);assert result['status']=='PASSED'
 items[record['mechanism']]=dict(mechanism=record['mechanism'],bundle=folder.as_posix(),review=ref(review),verification=result,proof='OWN_FRESH_PROCESS_RUN')
 print('VERIFIED '+stem,flush=True)
inputs={load(Path(i['acceptance_bundle'])/'acceptance-record.json')['mechanism']:i for i in load(b/'RF-48-inputs-r6.json')['items']}
assert {r['mechanism'] for r in plan['runs']}==set(items)
for group in plan['groups']:
 for name in group['members']:
  if name in items:continue
  assert group['acceptance_on_rf'] and group['reuse_representative']
  rep=items[group['representative']];assert rep['proof']=='OWN_FRESH_PROCESS_RUN'
  own=inputs[name];stem='RF-reuse-'+hashlib.sha256(name.encode()).hexdigest()[:8];folder=b/('evidence/'+stem+'-final-bundle')
  result=representative(acceptance=own['acceptance_bundle'],acceptance_environment=own['environment'],representative_bundle=rep['bundle'],output=folder)
  review=b/(stem+'-chain-review.json');save(review,result)
  items[name]=dict(mechanism=name,bundle=folder.as_posix(),review=ref(review),proof='RF_SAME_CLASS_EXACT_DEPLOYMENT_REPRESENTATIVE',representative=group['representative'])
  print('VERIFIED_REPRESENTATIVE '+name,flush=True)
assert set(items)==set(inputs) and len(items)==48 and '15.alias_detach' not in items
for label in ('RF-text','RF-dual','RF-vision','RF-comm'):
 assert load(b/(label+'-window-controls-review.json'))['status']=='RF_WINDOW_INSTALL_AND_ISOLATION_VERIFIED'
save(b/'RF-48-final-bundle-index-r6.json',dict(status='ALL_FINAL_RELEASE_CHAINS_VERIFIED',implementation_sha256=impl,actual_runs=42,representative_reuse=6,items=[items[n] for n in sorted(items)],qualification_granted=False,l3_registration_still_required=True))
print('ALL_48_FINAL_RELEASE_CHAINS_VERIFIED',flush=True)
