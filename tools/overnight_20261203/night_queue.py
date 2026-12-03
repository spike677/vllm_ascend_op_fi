"""Sequential bounded night windows; STOP always wins, no automatic retry of evidence."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from range_evidence import invalid_batch_attempt
ROOT=Path('/home/dcat-overnight-20261203')
def now():return datetime.now(timezone.utc).isoformat()
def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def evidence():
    result=set()
    for row in json.loads((ROOT/'windows.json').read_bytes())['windows']:
        p=Path(row['root'])/'service/range-summary.json'
        if p.exists():
            for item in json.loads(p.read_bytes())['items']:
                if 'scenario' in item and not invalid_batch_attempt(row['root'],item):result.add((item['mechanism'],item['scenario']))
    return result
def run(root,source):
    import os
    if root.parent!=ROOT or source.parent!=ROOT:raise ValueError('NIGHT_QUEUE_PATH_INVALID')
    if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
    root.mkdir(exist_ok=False)
    sys.path.insert(0,str(source));from range_plan import representatives,scenarios
    plan=representatives(json.loads((ROOT/'release/registration/formal-registry.json').read_bytes()))
    ledger=json.loads((ROOT/'windows.json').read_bytes());ledger['windows'].append(dict(root=str(root),controller_pid=os.getpid(),controller_pid_marker='night_queue.py',started_at=now()));save(ROOT/'windows.json',ledger)
    state=dict(status='RUNNING',started_at=now(),windows=[],qualification_granted=False);save(root/'queue.json',state)
    try:
        # Continue the already-open first window without launching another server.
        for row in ledger['windows']:
            p=Path(row['root'])/'window.json'
            while p.exists() and not json.loads(p.read_bytes()).get('ended_at'):
                if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
                time.sleep(5)
        for profile in ('text','b8','8k','vision','communication'):
            required={(r['mechanism'],s['name']) for r in plan if r['profile']==profile for s in scenarios()}
            while required-evidence():
                if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
                before=evidence();window=ROOT/('range-'+profile+'-q'+str(time.time_ns()))
                state.update(active_window=str(window),pending_cases=len(required-before));save(root/'queue.json',state)
                with (root/(window.name+'.log')).open('w') as f:
                    p=subprocess.run([sys.executable,str(source/'night_window.py'),'run','--root',str(window),'--kind','range','--profile',profile,'--source',str(source)],stdout=f,stderr=subprocess.STDOUT,timeout=7190)
                result=json.loads((window/'window.json').read_bytes()) if (window/'window.json').exists() else dict(status='NO_WINDOW_RECORD',process_exit=p.returncode)
                state['windows'].append(dict(root=str(window),status=result['status']));save(root/'queue.json',state)
                if not (evidence()-before):raise ValueError('NO_NEW_CASE_EVIDENCE_REQUIRES_REVIEW:'+str(window))
        for kind,profile in (('qwen-readonly','vision'),('v2-readonly','text')):
            if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
            window=ROOT/(kind+'-'+str(time.time_ns()));state['active_window']=str(window);save(root/'queue.json',state)
            with (root/(window.name+'.log')).open('w') as f:
                p=subprocess.run([sys.executable,str(source/'night_window.py'),'run','--root',str(window),'--kind',kind,'--profile',profile,'--source',str(source)],stdout=f,stderr=subprocess.STDOUT,timeout=7190)
            result=json.loads((window/'window.json').read_bytes());state['windows'].append(dict(root=str(window),status=result['status']));save(root/'queue.json',state)
            if result['status']!='PASSED':raise ValueError('READONLY_REVIEW_REQUIRED:'+str(window))
        state['status']='COMPLETE_PENDING_EVIDENCE_REVIEW'
    except BaseException as error:state.update(status='STOPPED_REQUIRES_REVIEW',error=repr(error))
    finally:state.update(ended_at=now(),active_window=None);save(root/'queue.json',state)
    print(json.dumps(state),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args();run(a.root,a.source)
