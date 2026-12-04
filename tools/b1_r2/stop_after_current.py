"""Owner-requested early stop after the active demonstration restores and audits."""
import datetime,json,os,signal,subprocess,time
from pathlib import Path

def run(root,controller_pid):
    root=Path(root).resolve();assert root.parent==Path('/home/dcat-q38-full-20261201')
    command=Path('/proc/'+str(controller_pid)+'/cmdline').read_bytes()
    assert str(root).encode() in command and b'window.py' in command
    os.kill(controller_pid,signal.SIGSTOP)
    original=json.loads((root/'state.json').read_bytes())
    (root/'owner-stop-original-state.json').write_text(json.dumps(original,indent=2)+'\n')
    deadline=time.monotonic()+2000
    while True:
        rows=[json.loads(p.read_bytes()) for p in root.glob('row-*/run.json')]
        if rows and all(r['status']!='RUNNING' for r in rows):break
        if time.monotonic()>deadline:raise TimeoutError('CURRENT_ROW_STILL_ACTIVE_PARENT_REMAINS_PAUSED')
        time.sleep(5)
    assert all(r['status']=='PASSED_AWAIT_ORIGINAL_REVIEW' and not r['active_at_end'] for r in rows),'CURRENT_ROW_FAILED_REQUIRES_REVIEW'
    for p in root.glob('row-*/audit.json'):
        a=json.loads(p.read_bytes());assert sorted(r['rank'] for r in a['ranks'])==[0,1]
        assert all(r[k]==0 for r in a['ranks'] for k in ('leases','owners','bindings','wrappers'))
    service=root/'service'
    (service/'host-complete.json').write_text(json.dumps(dict(status='PASSED',scope='completed rows only; owner stopped remaining rows'))+'\n')
    deadline=time.monotonic()+150
    while not (service/'final-audit.json').exists() or Path('/run/dcatpfi/current/index.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('HOST_FINAL_AUDIT_OR_UNPUBLISH_PENDING')
        time.sleep(2)
    final=json.loads((service/'final-audit.json').read_bytes())
    assert len(final)==2 and all(r[k]==0 for r in final for k in ('leases','owners','bindings','wrappers'))
    name='dcat-q38-'+root.name
    info=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
    assert info['Config']['Labels'].get('dcat.task')=='q38-full'
    subprocess.run(['docker','stop','--time','45',name],check=True,timeout=65)
    (root/'release').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())
    def monitors():
        result=[]
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:c=p.read_bytes()
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if b'exclusive_window.py' in c and str(root).encode() in c:result.append(int(p.parent.name))
        return result
    deadline=time.monotonic()+50
    while monitors():
        if time.monotonic()>deadline:raise TimeoutError('ISOLATION_MONITOR_STILL_PRESENT')
        time.sleep(2)
    os.kill(controller_pid,signal.SIGTERM);os.kill(controller_pid,signal.SIGCONT)
    result=dict(original,status='USER_STOPPED_AFTER_CURRENT_ITEM',phase='WINDOW_CLOSED',
                isolation_removed=True,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                completed_rows=[dict(row=r['row'],mechanism=r['mechanism']) for r in rows],
                owner_stop_reason='2026-12-04: remaining text rows deferred to owner manual screenshots',
                final_audit_zero=True,controller_stopped_after_child_cleanup=True)
    (root/'state.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],completed=result['completed_rows'],isolation_removed=True)),flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1],int(sys.argv[2]))
