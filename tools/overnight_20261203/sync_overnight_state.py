"""Reconcile observed window/step events; preserve failures and CPU checkpoints."""
import argparse,hashlib,json,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

REMOTE="""from pathlib import Path
import hashlib,json
root=Path('/home/dcat-overnight-20261203');out={'windows':[],'preflights':[]}
for p in sorted(root.glob('kitcheck-r*/window.json')):
 row=json.loads(p.read_bytes());row['root']=str(p.parent);row['window_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 state=p.parent/'kit-state.json'
 if state.exists():row['steps_detail']=json.loads(state.read_bytes()).get('steps',{})
 service=p.parent/'service/service.json'
 if service.exists():
  value=json.loads(service.read_bytes());row['service_status']=value['status'];row['service_error']=value.get('error');row['service_sha256']=hashlib.sha256(service.read_bytes()).hexdigest()
 out['windows'].append(row)
for p in sorted(root.glob('preflight-r*/docker.log')):
 text=p.read_text();out['preflights'].append(dict(root=str(p.parent),log_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),all_dry_run_steps=all('DRY_RUN '+s+':' in text for s in ['host_setup','start_service','rollback']+['T'+str(i) for i in range(11)]),error='Traceback (most recent call last)' in text))
print(json.dumps(out))
"""

def main(path):
    p=subprocess.run(['ssh','npu-dual','python3','-'],input=REMOTE,text=True,capture_output=True,timeout=45)
    if p.returncode:raise RuntimeError(p.stderr)
    actual=json.loads(p.stdout);state=json.loads(path.read_bytes());now=datetime.now(timezone.utc).isoformat()
    state['windows']=actual['windows'];state['preflights']=actual['preflights'];state['updated_at']=now
    events=state.setdefault('stage_events',[]);keys={e['key'] for e in events}
    for window in actual['windows']:
        for event,time in [('OPEN',window.get('started_at')),('CLOSE',window.get('ended_at'))]:
            key=window['root']+':'+event
            if time and key not in keys:events.append(dict(key=key,event=event,time=time,observed_at=now,status=window['status'] if event=='CLOSE' else 'RUNNING'))
        for name,step in window.get('steps_detail',{}).items():
            key=window['root']+':'+name+':'+step['status']
            if key not in keys:events.append(dict(key=key,event='STAGE',stage=name,status=step['status'],time=step.get('ended_at',step.get('started_at')),observed_at=now))
    running=[w for w in actual['windows'] if not w.get('ended_at')]
    state['active_window']=running[-1]['root'] if running else None
    last=actual['windows'][-1] if actual['windows'] else {}
    state['tasks']['kit_a2']=dict(status=last.get('status','PENDING'),root=last.get('root'),kit_manifest_sha256=last.get('kit_manifest_sha256'),
        latest_steps={k:v['status'] for k,v in last.get('steps_detail',{}).items()},failure_count=sum(w['status']=='FAILED' for w in actual['windows']))
    state['tasks']['kit_dry_run']=dict(status='PASSED' if actual['preflights'] and actual['preflights'][-1]['all_dry_run_steps'] and not actual['preflights'][-1]['error'] else 'PENDING',latest=actual['preflights'][-1] if actual['preflights'] else None)
    state['tasks']['yellow_kit']['status']='RUNNING_NOT_READY'
    for key in ('b2_candidate','architecture','model_adapter','readonly_census'):
        state['tasks'][key]['execution_state']='PAUSED_UNTIL_KIT_READY_OWNER_DECISION'
    temp=path.with_suffix('.sync.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(path)
    print(json.dumps(dict(active_window=state['active_window'],kit_a2=state['tasks']['kit_a2'],events=len(events)),ensure_ascii=False),flush=True)
    return state['active_window']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--watch-seconds',type=int,default=0);a=p.parse_args()
    if not 0<=a.watch_seconds<=7200:raise ValueError('BOUNDED_STATE_WATCH_REQUIRED')
    end=time.monotonic()+a.watch_seconds
    while True:
        active=main(a.state)
        if not active or time.monotonic()>=end:break
        time.sleep(10)
