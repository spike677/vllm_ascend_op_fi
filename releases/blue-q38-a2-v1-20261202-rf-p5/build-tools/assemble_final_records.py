from pathlib import Path
import json,hashlib,sys,copy
from collections import Counter
from final_registration import build
from dcatpfi_tools.records import generate,export_cfe,verify_l3
from tools.effect_offline_summary import summarize as summarize_effect
b=Path('experiments/q38_a2_full_20261201');d=Path('docs/worker_core_v1/q38_a2_full_20261201')
def load(p):return json.loads(Path(p).read_bytes())
def ref(p):
 p=Path(p);return dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def checked(ref,base=None):
 p=Path(ref['path']);p=base/p if base and not p.is_absolute() else p
 assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256'],str(p)
 return load(p)
idx=load(sys.argv[1]);out=Path(sys.argv[2]);assert not out.exists()
impl='2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755'
metadata=load('dcatpfi_tools/metadata.json')['mechanisms'];meta={m['mechanism']:m for m in metadata}
assert idx['implementation_sha256']==impl
registration=build([x['bundle'] for x in idx['items']],impl,metadata,out)
formal=load(out/'l3.json');by={x['mechanism']:x for x in formal['records']};assert len(by)==len(idx['items'])
inputs=load(b/'RF-48-inputs-r6.json')['items'];accept={}
for i in inputs:
 a=load(Path(i['acceptance_bundle'])/'acceptance-record.json');accept[a['mechanism']]=(i,a)
plans=load(d/'p4-regression-plan.json');closed_alias=load(b/'R6-alias-closed-census-effects.json')
rows=[];effects=[];acceptance_records=[]
for p in plans['entries']:
 name=p['mechanism']
 if name=='15.alias_detach':
  assert name not in by
  rows.append(dict(mechanism=name,status='V1_CLOSED',qualification_granted=False,class_id=meta[name]['class_id'],profile=p['profile'],resolved_targets=closed_alias['resolved_targets'],resolved_target_count=closed_alias['resolved_target_count'],review=ref(b/'R6-alias-v1-closed.json'),originals=ref(b/'R6-alias-closed-census-effects.json'),reason=closed_alias['reason']))
  effects.append(dict(mechanism=name,status='V1_CLOSED',effect=closed_alias['cycles'][0]['effect'],source=ref(b/'R6-alias-closed-census-effects.json'),qualification_granted=False));continue
 assert name in by,'MISSING_FINAL_CHAIN:'+name
 r=by[name];i,a=accept[name];ad=Path(i['acceptance_bundle']);consistency=checked(a['consistency'],ad);scalar=checked(consistency['cycles'][0],ad)
 ef=summarize_effect(scalar)
 entry=next(x for x in idx['items'] if x['mechanism']==name)
 rows.append(dict(mechanism=name,status='FORMAL_PASS',qualification_granted=True,class_id=r['class_id'],profile=p['profile'],deployment_sha256=r['deployment_sha256'],acceptance_implementation_sha256=a['implementation_sha256'],final_implementation_sha256=impl,registration_sha256=r['registration_sha256'],resolved_targets=r['resolved_targets'],resolved_target_count=len(r['resolved_targets']),acceptance_record=ref(ad/'acceptance-record.json'),final_record=ref(Path(entry['bundle'])/'final-record.json'),release_chain=r['release_chain'],census=r['census'],scope='BLUE_A2_026_QWEN38_W8A8_TP2_EXACT_REGISTERED_DEPLOYMENT'))
 summary_path=b/(Path(i['environment']).name.removesuffix('-environment.json')+'-summary.json');summary=load(summary_path)
 effects.append(dict(mechanism=name,status='FORMAL_PASS',effect=ef,scalar_original=consistency['cycles'][0],source_bundle=str(ad),acceptance_summary=ref(summary_path),wall_seconds=summary.get('wall_seconds'),wall_seconds_reason=None if summary.get('wall_seconds') is not None else 'LEGACY_COMPACT_SUMMARY_DID_NOT_PRESERVE_DURATION',cycles=summary['cycles'],effect_grade=None,grade_policy='E0_ONLY_NO_E1_E4',truncated_answer_accuracy_not_claimed=True))
 ar=copy.deepcopy(r);ar.pop('registration_sha256');ar.update(mode='PRODUCT_ACCEPTANCE_ONLY',implementation_status='DEV_VERIFIED',applicability='ACCEPTANCE_REQUIRED',qualification_granted=False);acceptance_records.append(ar)
assert len(rows)==49 and len(effects)==49 and len({x['mechanism'] for x in rows})==49
counts=dict(Counter(x['status'] for x in rows))
allstates=dict(FORMAL_PASS=counts.get('FORMAL_PASS',0),E0=counts.get('E0',0),NOT_APPLICABLE=counts.get('NOT_APPLICABLE',0),V1_CLOSED=counts.get('V1_CLOSED',0))
save(out/'49-variant-status.json',dict(schema='dcat.q38.final_status.v1',implementation_sha256=impl,combination='BLUE_A2_QWEN38_W8A8_026_CANN91_TP2',counts=allstates,items=rows))
save(out/'49-actual-target-census.json',dict(schema='dcat.q38.final_census.v1',implementation_sha256=impl,items=rows,qualification_scope='Only FORMAL_PASS records; closed hits retained as observations'))
save(out/'49-effects.json',dict(schema='dcat.q38.final_effects.v1',scope='Original acceptance cycle0; RF exact equivalence separately verified',items=effects,limitations=['No E1-E4 grading','Truncated answers are not accuracy scores','NaN/Inf finite-only metrics never describe the whole tensor','Sampling score/noise changes are distinct from model logits changes']))
ledger=load(d/'v1-ledger-scope-D032.json');lookup={r['mechanism']:r for r in rows}
for row in ledger['rows']:
 for variant in row['variants']:
  vr=lookup[variant['mechanism']];variant.update(current_state=vr['status'],formal_qualification=vr['qualification_granted'],final_variant=vr)
 if row['variants']:
  states={x['current_state'] for x in row['variants']};row['state']='FORMAL_PASS' if states=={'FORMAL_PASS'} else 'V1_CLOSED' if states=={'V1_CLOSED'} else 'MIXED';row['formal_qualification']=any(x['formal_qualification'] for x in row['variants'])
ledger.update(schema='dcat.q38.final_41_row_ledger.v1',note='31 rows map to the 49 variants; 10 outside-scope rows remain outside and are not counted as closed variants',qualification_granted=True,implementation_sha256=impl)
ledger['historical_scope_sources']=ledger.pop('sources')
ledger['scope_snapshot']=ref(d/'v1-ledger-scope-D032.json')
ledger['sources']=[ref(Path(sys.argv[1])),ref(Path('dcatpfi_tools/metadata.json')),ref(out/'49-variant-status.json')]
ledger['counts'].update(formal_pass=allstates['FORMAL_PASS'],closed_variants=allstates['V1_CLOSED'],formal_rows=sum(r['formal_qualification'] for r in ledger['rows']))
save(out/'41-row-ledger.json',ledger)
a=generate(metadata,dict(implementation_sha256=impl,records=acceptance_records),{},out);verify_l3(a['records']);save(out/'acceptance-l3.json',a)
cfe,included=export_cfe(metadata,a['records'],'PRODUCT_ACCEPTANCE_ONLY');assert set(included)==set(by)
with (out/'acceptance.cfe').open('x',encoding='utf8',newline='\n') as f:f.write(cfe)
lines=['# A2 + 0.26 v1 效果表','','所有指标来自原验收原件；RF 指纹与跨进程证明见 L3。仅采用 E0 判定，不评 E1–E4，不将短生成结果当作完整回答准确率。','','| 机制 | 状态 | ΔNLL | PPL 比 | 非有限数 | 文本变化 |','|---|---|---:|---:|---:|---|']
for x in effects:
 e=x['effect'];lines.append('| '+x['mechanism']+' | '+x['status']+' | '+str(e.get('delta_nll_mean'))+' | '+str(e.get('ppl_ratio'))+' | '+str(e.get('nonfinite_count'))+' | '+str(e.get('text_changed'))+' |')
lines+=['','缺失指标的具体原因、KL/JS、top1、排名、L2、首分歧位置、answer_review 和耗时详见 49-effects.json；数值为 null 时不补默认值。']
with (out/'effects.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
save(b/'RF-final-registration-review-r6.json',dict(**registration,counts=allstates,derived={p.name:ref(p) for p in out.iterdir() if p.is_file()}))
print(json.dumps(dict(status=registration['status'],counts=allstates,actual_target_rows=sum(r['resolved_target_count'] for r in rows)),ensure_ascii=False))
