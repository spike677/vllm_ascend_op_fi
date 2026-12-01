"""Preserve partial diagnostics without granting a failed run qualification."""
import hashlib,json,sys
import re
from pathlib import Path
from tensor_evidence import compare
from analyze_tensor_evidence import request_slices
HERE=Path(__file__).resolve().parent

def main():
 h=sys.argv[1];root=HERE/'evidence'/h;raw=(root/'evidence/report.json').read_bytes();r=json.loads(raw)
 assert r['status']=='FAILED' and r['case']=='alias_g22'
 rows={x['stage']:x for x in r['runs']};files={}
 for row in r['runs']:
  for rank in row['ranks']:
   for m in rank['trace'].get('tensor_files',[]):
    b=(root/'evidence'/m['path']).read_bytes()
    assert len(b)==m['bytes'] and hashlib.sha256(b).hexdigest()==m['sha256']
    step=0 if m['forward_kind']=='prefill' else int(m['forward_kind'][6:])
    for request,part_meta,part in request_slices(m,b,rank['schedule'][step],row['outputs']):
     files[(m['rank'],m['stage'],request,m['forward_kind'],m['tensor'])]=(part_meta,part)
 effects=[];consumers=[]
 for rank in (0,1):
  for request in range(len(rows['baseline']['outputs'])):
   for kind in ('prefill','decode1'):
    for name in ('hidden','full_hidden','logits'):
     m,b=files[(rank,'baseline',request,kind,name)]
     effects.append(dict(rank=rank,request_index=request,forward_kind=kind,tensor=name,**compare(b,files[(rank,'fault',request,kind,name)][1],m)))
  a=rows['fault']['ranks'][rank]['alias']
  consumers.append(dict(rank=rank,calls=len(a),all_injection_enabled=all(x['injection_enabled'] for x in a),
   all_gate_read_same_storage=all(x['direct_consumer_same_storage'] for x in a),
   all_projection_read_produced_value=all(x['projection_reads_exact_produced_value'] for x in a),
   all_device_consumer_completed=all(x['device_consumer_completed'] for x in a),
   changed_calls=sum(x['changed_elements']>0 for x in a),changed_elements=sum(x['changed_elements'] for x in a),
   resources_zero_at_fault_boundary=rows['fault']['ranks'][rank]['resources_zero']))
 outputs={phase:row['outputs'] for phase,row in rows.items() if phase in ('baseline','baseline_repeat','fault')}
 signature=lambda phase:[x['trace']['steps'] for x in rows[phase]['ranks']]
 historical=json.loads((HERE.parent/'historical_three_qwen38_20261130/evidence/g22/evidence/report.json').read_bytes())
 expected=next(x for x in historical['runs'] if x['stage']=='fault')['outputs']
 differences=[]
 for i,(b,f) in enumerate(zip(rows['baseline']['outputs'],rows['fault']['outputs'])):
  q=r['selection']['selected_indices'][i];e=expected[q]
  differences.append(dict(original_question=q+1,reference_text=e['text'],current_text=f['text'],reference_tokens_equal=e['token_ids']==f['token_ids'],
   first_different_token=next((j+1 for j,(x,y) in enumerate(zip(b['token_ids'],f['token_ids'])) if x!=y),None),clearly_abnormal=bool(re.search(r'!{8,}',f['text']))))
 single=len(differences)==1
 result=dict(attempt=h,qualified=False,error=r['error'],report_sha256=hashlib.sha256(raw).hexdigest(),
  scope='Original g22 question 8 alone' if single else 'Original g22 eight-request batch',
  interpretation='Injection and consumer evidence exist, but the current fault answer is correct and equals baseline.' if single else 'Seven answers visibly abnormal. Q8 shifts its first text divergence to token 3. Historical exact-text guard rejected before fault_repeat; two-owner consistency was NOT tested.',
  historical_comparison=differences,
  first_nonfinite_forward_by_rank=[next((i for i,s in enumerate(x['trace']['steps']) if s['logits']['nan'] or s['logits']['positive_inf'] or s['logits']['negative_inf']),None) for x in rows['fault']['ranks']],
  effects=effects,consumers=consumers,outputs=outputs,
  baseline_transparency=signature('baseline')==signature('baseline_repeat'),
  fault_transparency=None,recovery=None,
  stopped_before='fault_repeat, off and health: exact historical anomaly guard rejected the run',
  collection_delivery=False)
 (HERE/'artifacts'/(h+'-rejected-case.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(dict(attempt=h,qualified=False,effects=len(effects),baseline_transparency=result['baseline_transparency'],consumers=consumers)))

if __name__=='__main__':main()
