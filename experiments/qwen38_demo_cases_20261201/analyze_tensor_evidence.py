"""Separate effect, restoration and observer transparency using stored complete tensors."""
import argparse,hashlib,json,re
from pathlib import Path
from tensor_evidence import compare,decode
HERE=Path(__file__).resolve().parent

def request_slices(meta,raw,schedule,outputs):
 """Join saved batch rows to output requests using actual scheduler IDs."""
 ids=schedule['ids'];counts=schedule['counts']
 assert len(ids)==len(set(ids))==len(outputs) and len(ids)==len(counts)
 indices={o['request_id']:i for i,o in enumerate(outputs)}
 external=[i if i in indices else (m[1] if (m:=re.fullmatch(r'([0-9]+)-[0-9a-f]{8}',i)) else None) for i in ids]
 assert len(set(external))==len(ids) and set(external)==set(indices), 'REQUEST_ROW_JOIN_UNPROVEN'
 assert len(meta['shape'])==2
 widths={'torch.bfloat16':2,'torch.float16':2,'torch.float32':4,'torch.float64':8}
 rowbytes=meta['shape'][1]*widths[meta['dtype']]
 lengths=counts if meta['tensor']=='full_hidden' else [1]*len(ids)
 assert sum(lengths)==meta['shape'][0] and len(raw)==sum(lengths)*rowbytes
 offset=0;result=[]
 for request_id,external_id,length in zip(ids,external,lengths):
  b=raw[offset*rowbytes:(offset+length)*rowbytes];offset+=length
  m=dict(meta,request_index=indices[external_id],shape=[length,meta['shape'][1]],bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),
         slice_source_sha256=meta['sha256'],actual_request_id=request_id,external_request_id=external_id)
  result.append((indices[external_id],m,b))
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
 root=HERE/'evidence'/a.attempt;raw=(root/'evidence/report.json').read_bytes();r=json.loads(raw)
 assert r['status']=='COMPLETED_PENDING_REVIEW'
 research=r['case']=='alias_g22';rows={x['stage']:x for x in r['runs']};files={};source_files=[]
 for row in r['runs']:
  for rank in row['ranks']:
   trace=rank['trace'] if research else rank
   for m in trace.get('tensor_files',[]):
    f=root/'evidence'/m['path'];b=f.read_bytes()
    assert len(b)==m['bytes'] and hashlib.sha256(b).hexdigest()==m['sha256']
    if research:
     step=0 if m['forward_kind']=='prefill' else int(m['forward_kind'][6:])
     pieces=request_slices(m,b,rank['schedule'][step],row['outputs'])
    else:pieces=[(m['request_index'],m,b)]
    for request,part_meta,part_bytes in pieces:
     key=(m['rank'],m['stage'],request,m['forward_kind'],m['tensor'])
     assert key not in files;files[key]=(part_meta,part_bytes)
    source_files.append(m)
 assert files,'FULL_TENSORS_NOT_RETAINED'
 effects=[];recovery=[];transparency=[];sampling=[]
 request_count=len(rows['baseline']['outputs'])
 for rank in (0,1):
  for request in range(request_count):
   for kind in ['prefill']+['decode'+str(i) for i in range(1,r.get('capture_steps',2))]:
    for name in ('hidden','full_hidden','logits'):
     key=lambda phase:(rank,phase,request,kind,name)
     meta,normal=files[key('baseline')];fault=files[key('fault')][1]
     effect=compare(normal,fault,meta)
     assert effect['changed_elements']>0,('FAULT_NO_EFFECT',rank,request,kind,name)
     effects.append(dict(rank=rank,request_index=request,forward_kind=kind,tensor=name,
         row_join=dict(normal_request_id=meta.get('actual_request_id'),fault_request_id=files[key('fault')][0].get('actual_request_id'),
                       normal_slice_sha256=meta['sha256'],fault_slice_sha256=files[key('fault')][0]['sha256']),**effect))
     for phase in ('off','health'):
      same=normal==files[key(phase)][1];assert same,('RECOVERY_BYTES_DIFFER',key(phase))
      recovery.append(dict(rank=rank,request_index=request,forward_kind=kind,tensor=name,stage=phase,bytes_equal=same))
     for phase,observed in [('baseline','baseline_repeat' if research else 'capture_baseline'),('fault','fault_repeat' if research else 'capture_fault')]:
      same=files[key(phase)][1]==files[key(observed)][1];assert same,('OBSERVER_BYTES_DIFFER',key(observed))
      transparency.append(dict(rank=rank,request_index=request,forward_kind=kind,tensor=name,stage=phase,bytes_equal=same))
     if name=='logits':
      import numpy as np
      values=decode(fault,meta['dtype']).reshape(meta['shape'])
      output=rows['fault']['outputs'][request];output=output if research else output['choices'][0]
      token=output['token_ids'][0 if kind=='prefill' else int(kind[6:])]
      sampling.append(dict(rank=rank,request_index=request,forward_kind=kind,returned_token_id=token,
          saved_logits_numpy_argmax=[int(x) for x in np.argmax(values,axis=-1)],
          nan=effect['fault_nonfinite']['nan'],positive_inf=effect['fault_nonfinite']['positive_inf'],negative_inf=effect['fault_nonfinite']['negative_inf'],
          interpretation='Observed deterministic sampler output plus independent saved-tensor argmax; NaN has no mathematical ordering.'))
 result=dict(schema='qwen38.full_tensor.effects.v1',attempt=a.attempt,report_sha256=hashlib.sha256(raw).hexdigest(),
  complete=True,hidden_definition='hidden is the complete sample_hidden_states input to compute_logits; full_hidden additionally covers all prompt hidden rows',
  effects=effects,recovery=recovery,transparency=transparency,sampling=sampling,raw_tensor_files=source_files)
 target=HERE/'artifacts'/(a.attempt+'-tensor-effects.json');target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
 print(json.dumps(dict(attempt=a.attempt,passed=True,effects=len(effects),raw_tensors=len(source_files))))
if __name__=='__main__':main()
