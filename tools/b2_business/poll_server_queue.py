import subprocess,json,datetime
from pathlib import Path
code="""import pathlib,json
q=pathlib.Path('/home/dcat-q38-full-20261201/b2-server-queue-20261205');s=json.loads((q/'state.json').read_bytes());out=dict(queue=s,pause=(q/'PAUSE').exists())
if s.get('active_window'):
 w=s['windows'][s['active_window']];r=pathlib.Path(w['root']);p=r/'state.json'
 if p.exists():out['window']=json.loads(p.read_bytes())
 phase=out.get('window',{}).get('phase','')
 runs=[]
 for p in r.glob('row-*/run.json'):
  try:v=json.loads(p.read_bytes())
  except json.JSONDecodeError:continue
  runs.append(dict(path=p.name,mechanism=v.get('mechanism'),status=v.get('status'),error=v.get('error')))
 out['runs']=runs
 if s['status']=='FAILED' or any(x.get('status')=='FAILED' for x in runs):out['controller_tail']=(r/'controller.log').read_text(errors='replace')[-3000:]
print(json.dumps(out))
"""
p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
s=json.loads(p.stdout);Path('.codex-tmp/b2/server-snapshot.json').write_text(json.dumps(s,indent=2)+'\n')
doc=Path('docs/worker_core_v1/q38_a2_full_20261201');p=doc/'overnight-state-20261204.json';state=json.loads(p.read_bytes())
state['server_queue'].update(heartbeat_utc=s['queue']['updated_utc'],status=s['queue']['status'],completed_items=len(s['queue']['items']))
state['stage5_progress']['server_items_collected']=len(s['queue']['items'])
if s.get('window'):
 state['current_npu_window']=dict(s['window'],root=s['queue']['windows'][s['queue']['active_window']]['root'],isolation_removed=s['window'].get('isolation_removed',False))
else:
 state['current_npu_window']=None
state['server_queue']['windows']=s['queue']['windows']
qpath=doc/'b2-worker-registration-queue-20261205.json'
q=json.loads(qpath.read_bytes())
for i,g in enumerate(q['groups']):
 w=s['queue']['windows'].get('worker-group-'+str(i))
 if not w or g['status']=='FINAL_CHAINS_VERIFIED':continue
 g.update(server_status=w['status'],root=w['root'],isolation_removed=w.get('isolation_removed',False))
 if w['status']=='RUNNING':g['status']='SERVER_RUNNING'
 elif w['status']=='COLLECTED_SHA_AND_AUDIT_VERIFIED':g['status']='COLLECTED_PENDING_INDEPENDENT_REVIEW'
q['server_status']=s['queue']['status'];qpath.write_text(json.dumps(q,indent=2)+'\n')
state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();p.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(s))
