"""Continuously mirror actual night stages without overwriting published kit proof."""
import argparse,json,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
REMOTE="""import json,hashlib
from pathlib import Path
r=Path('/home/dcat-overnight-20261203');rows=[]
for w in json.loads((r/'windows.json').read_bytes())['windows']:
 p=Path(w['root'])/'window.json'
 if not p.exists():continue
 d=json.loads(p.read_bytes())
 if d.get('kind') not in ('range','qwen-readonly','v2-readonly','v2-development'):continue
 d.update(root=str(p.parent),window_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 q=p.parent/'service/range-summary.json'
 if q.exists():
  s=json.loads(q.read_bytes());d['range_status']=s['status'];d['observations']=s['items'];d['range_sha256']=hashlib.sha256(q.read_bytes()).hexdigest()
 rows.append(d)
print(json.dumps({'windows':rows,'owner_stop':(r/'STOP').exists()}))
"""

def write_state(state,path,mirror):
    raw=json.dumps(state,ensure_ascii=False,indent=2)+'\n'
    for dest in (path,mirror):
        if dest:
            temp=dest.with_suffix('.night.tmp');temp.write_text(raw,encoding='utf8');temp.replace(dest)

def sync_error(path,mirror,error):
    state=json.loads(path.read_bytes());now=datetime.now(timezone.utc).isoformat()
    prior=state.get('sync_health',{})
    state['sync_health']=dict(status='RETRYING',last_success_at=prior.get('last_success_at'),
        error_type=type(error).__name__,error=str(error),observed_at=now,
        consecutive_errors=prior.get('consecutive_errors',0)+1)
    state['active_window_observation_stale']=True
    state.setdefault('stage_events',[]).append(dict(key='STATE_SYNC_ERROR:'+now,event='STATE_SYNC_ERROR',time=now,error_type=type(error).__name__))
    write_state(state,path,mirror)
def sync(path,mirror):
    p=subprocess.run(['ssh','npu-dual','python3','-'],input=REMOTE,text=True,capture_output=True,timeout=45)
    if p.returncode:raise RuntimeError(p.stderr)
    actual=json.loads(p.stdout);state=json.loads(path.read_bytes());now=datetime.now(timezone.utc).isoformat()
    state.update(night_windows=actual['windows'],updated_at=now,owner_stop=actual['owner_stop'])
    state['sync_health']=dict(status='OK',last_success_at=now,consecutive_errors=0)
    state['active_window_observation_stale']=False
    running=[w for w in actual['windows'] if not w.get('ended_at')];state['active_window']=running[-1]['root'] if running else None
    events=state.setdefault('stage_events',[]);keys={e['key'] for e in events}
    for w in actual['windows']:
        for action,stamp in [('OPEN',w.get('started_at')),('CLOSE',w.get('ended_at'))]:
            key=w['root']+':'+action
            if stamp and key not in keys:events.append(dict(key=key,event=action,time=stamp,observed_at=now,status=w['status'] if action=='CLOSE' else 'RUNNING'));keys.add(key)
        for r in w.get('observations',[]):
            key=w['root']+':'+r['mechanism']+':'+r['scenario']
            if key not in keys:events.append(dict(key=key,event='STAGE',time=now,status=r['status'],evidence=r['path']));keys.add(key)
    for kind,task in [('range','range_smoke'),('qwen-readonly','readonly_census'),('v2-readonly','v2_readonly'),('v2-development','v2_development')]:
        rows=[w for w in actual['windows'] if w['kind']==kind]
        if rows:
            recorded=state['tasks'].get(task,{})
            recorded.update(status='RUNNING' if any(not w.get('ended_at') for w in rows) else 'COLLECTION_CLOSED',
                windows=[w['root'] for w in rows],completed_observations=sum(len(w.get('observations',[])) for w in rows))
            state['tasks'][task]=recorded
    write_state(state,path,mirror)
    print(json.dumps(dict(active=state['active_window'],windows=len(actual['windows']),observations=state['tasks'].get('range_smoke',{}).get('completed_observations',0))),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--mirror',type=Path);p.add_argument('--seconds',type=int,default=0);a=p.parse_args()
    if not 0<=a.seconds<=7200:raise ValueError('BOUNDED_WATCH_REQUIRED')
    end=time.monotonic()+a.seconds
    while True:
        try:sync(a.state,a.mirror)
        except (subprocess.TimeoutExpired,OSError,RuntimeError,json.JSONDecodeError) as error:
            sync_error(a.state,a.mirror,error)
            print(json.dumps(dict(sync='RETRYING',error_type=type(error).__name__)),flush=True)
            if a.seconds==0:raise
        if time.monotonic()>=end:break
        time.sleep(min(10,end-time.monotonic()))
