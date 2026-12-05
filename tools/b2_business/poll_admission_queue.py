"""Read formal queue state without changing the completed registration queue."""
import datetime,json
from pathlib import Path
from deploy_admission_queue import REMOTE,remote

def poll(remote_root=REMOTE,snapshot='.codex-tmp/b2/formal-server-snapshot.json'):
    code="""import pathlib,json
q=pathlib.Path(@ROOT@);s=json.loads((q/'state.json').read_bytes());out=dict(queue=s,pause=(q/'PAUSE').exists())
if s.get('active_window'):
 r=pathlib.Path(s['windows'][s['active_window']]['root'])
 if (r/'state.json').exists():out['window']=json.loads((r/'state.json').read_bytes())
 if s['status']=='FAILED':out['controller_tail']=(r/'controller.log').read_text(errors='replace')[-4000:]
print(json.dumps(out))
""".replace('@ROOT@',repr(remote_root))
    result=remote(code)
    Path(snapshot).write_text(json.dumps(result,indent=2)+'\n')
    path=Path('docs/worker_core_v1/q38_a2_full_20261201/overnight-state-20261204.json')
    state=json.loads(path.read_bytes());q=result['queue']
    state['stage6']='FORMAL_SERVER_'+q['status']
    state['formal_server_queue']=dict(root=remote_root,status=q['status'],heartbeat_utc=q['updated_utc'],collected=len(q['items']),windows=q['windows'],plan_sha256=q['plan_sha256'],executor_sha256=q['executor_sha256'],qualification_granted=False)
    state['current_npu_window']=dict(result['window'],root=q['windows'][q['active_window']]['root']) if result.get('window') else None
    state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    path.write_text(json.dumps(state,indent=2)+'\n')
    return dict(status=q['status'],collected=len(q['items']),phase=result.get('window',{}).get('phase'),error=q.get('error'))

if __name__=='__main__':print(json.dumps(poll()))
