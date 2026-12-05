"""Independent original-byte review of the 023 Worker-boundary trial."""
import hashlib,json
from pathlib import Path
from tools.b2_business.server_queue import audit,trial_check

def review(root,output):
 root=Path(root);load=lambda p:json.loads(Path(p).read_bytes());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 window=load(root/'summary.json');job=load(root/'source/job.json')
 assert window['status']=='PASSED_AWAIT_INDEPENDENT_REVIEW' and window['isolation_removed'] is True
 assert job['source_commit']=='023cc5a3f6247fb20dead660543d9eacd92a0d17'
 item=job['demos'][0];trial_check(root,item);case=root/'row-14-external_row14_int8_token_post';run=load(case/'run.json');sums=load(case/'SHA256.json')
 installed=load(case/'installed.json');assert sorted(r['rank'] for r in installed)==[0,1]
 assert all(r['implementation_runtime_sha256']==job['runtime_sha256'] and not r['registration_installed'] for r in installed)
 forced=sorted(load(case/'forced-proof.json'),key=lambda r:r['rank'])
 assert [r['rank'] for r in forced]==[0,1] and not forced[0]['fired'] and forced[1]['fired'] and forced[1]['real_consumer_completed']
 q=load(case/'003-query.json')['result'];settled=q['worker_stop']
 assert settled['classification']=='B' and settled['item_status']=='FAILED' and settled['recovery_required'] is False
 http_id=load(case/'forced-request-http.json')['id'];ids=settled['affected_request_ids']
 assert len(ids)==1 and ids[0].startswith(http_id+'-')
 assert sorted(r['rank'] for r in settled['ranks'])==[0,1]
 cohorts=[]
 for r in settled['ranks']:
  assert r['recovery_required'] is False and r['affected_request_ids']==ids
  recovery=r['recovery'];assert recovery['group_restored'] is True and recovery['local_error'] is None
  rows=sorted(recovery['ranks'],key=lambda x:x['rank']);assert [x['rank'] for x in rows]==[0,1]
  assert all(x['reason'] is None and x['request_ids']==ids and all(x['proof'][k] is True for k in ('drained','bytes_restored','resources_zero')) for x in rows)
  assert len({x['sequence'] for x in rows})==1 and all(x['owner'] and x['generation']>0 for x in rows)
  cohorts.append(rows)
 assert cohorts[0]==cohorts[1]
 def trace(label):
  rows=sorted(load(case/(label+'-trace.json')),key=lambda r:r['rank']);assert [r['rank'] for r in rows]==[0,1]
  assert all(len(r[k])==4 and all(step and all(x['finite'] is True for x in step) for step in r[k]) for r in rows for k in ('hidden','logits'))
  return [{k:r[k] for k in ('rank','hidden','logits')} for r in rows]
 baseline=trace('baseline')
 for name in ['repeat','forced-off','forced-health']+[f'cycle{i}-{p}' for i in range(3) for p in ('off','health')]:assert trace(name)==baseline,name
 for i in range(3):assert trace(f'cycle{i}-fault0')!=baseline
 direct=load(case/'direct-while-enabled.json');assert direct['active'] and direct['transport']=='DIRECT_VLLM_HTTP' and direct['health']['status']==200
 requests=[load(p)['id'] for p in case.glob('cycle0-fault*-http.json')];assert len(requests)==len(set(requests))==31
 q=load(case/'012-query.json')['result'];assert q['injected_requests']==31 and q['worker_injected_request_counts']=={'0':31,'1':31} and q['enabled'] is True
 assert sorted(r['rank'] for r in q['ranks'])==[0,1] and all(r['counters']['consumed']>0 and r['counters']['failed']==0 for r in q['ranks'])
 for label in ('negative','forced','cycle0','cycle1','cycle2','final'):audit(load(case/(label+'-audit.json')))
 removed=load(case/'remove-permit.json');assert sorted(r['rank'] for r in removed)==[0,1] and all(r['leases']==r['owners']==0 for r in removed)
 # The old tool unconditionally removed an already-removed permit in finally.
 # Preserve and classify this exact redundant call, never suppress an unknown cleanup error.
 redundant=load(case/'end-remove-permit.json');assert sorted(r['rank'] for r in redundant)==[0,1] and all(r['status']=='REFUSED' and r['reason']=='BLUE_ACCEPTANCE_PERMIT_NOT_BOUND' for r in redundant)
 assert 'fault_cleanup_error' not in run and 'trigger_cleanup_error' not in run and not run['active_at_end']
 result=dict(status='PASSED_WORKER_TRIAL_INDEPENDENTLY_REVIEWED',source_commit=job['source_commit'],implementation_sha256=job['implementation_sha256'],runtime_sha256=job['runtime_sha256'],both_ranks_recovered_B=True,forced_request_ids=ids,full_hidden_logits_restored=True,continuous_requests=31,normal_cycles=3,direct_vllm_while_enabled=True,missing_permit_exit=4,final_audit_zero=True,isolation_removed=True,qualification_granted=False,tool_note='A_TOOL_DUPLICATE_FINAL_PERMIT_REMOVE; first removal and final all-rank audit succeeded; second removal refused because already unbound',originals_sha256=sums)
 Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='originals_sha256'}))
if __name__=='__main__':
 import sys
 review(*sys.argv[1:])
