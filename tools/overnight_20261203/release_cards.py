"""Stop only ledger-owned night windows; retain all original evidence."""
import argparse,json,os,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/home/dcat-overnight-20261203')

def release(root=ROOT):
    root=Path(root).resolve()
    if root!=ROOT:raise ValueError('NIGHT_ROOT_NOT_APPROVED')
    root.mkdir(exist_ok=True)
    (root/'STOP').write_text(datetime.now(timezone.utc).isoformat())
    ledger=json.loads((root/'windows.json').read_bytes()) if (root/'windows.json').exists() else {'windows':[]}
    results=[]
    for row in ledger['windows']:
        window=Path(row['root']).resolve()
        if not window.is_relative_to(root) or window==root:raise ValueError('WINDOW_PATH_OUTSIDE_NIGHT_ROOT')
        window.mkdir(exist_ok=True);(window/'release').write_text(datetime.now(timezone.utc).isoformat())
        result=dict(root=str(window),actions=[],originals_preserved=True)
        name=row.get('container')
        if name:
            p=subprocess.run(['docker','inspect',name],capture_output=True)
            if p.returncode==0:
                item=json.loads(p.stdout)[0];labels=item['Config'].get('Labels') or {}
                if labels.get('dcat.kit.root')!=str(window) or labels.get('dcat.task') not in ('yellow-kit','night-readonly','night-range','night-development'):
                    result['actions'].append('FOREIGN_CONTAINER_PRESERVED')
                elif item['State']['Running']:
                    subprocess.run(['docker','stop','--time','30',name],check=True,timeout=45)
                    result['actions'].append('OWNED_CONTAINER_STOPPED')
        for key in ('watch_pid','controller_pid','monitor_pid'):
            pid=row.get(key)
            if type(pid)is not int or pid<=1:continue
            cmd=Path('/proc')/str(pid)/'cmdline'
            if not cmd.exists():continue
            raw=cmd.read_bytes().replace(b'\0',b' ').decode(errors='replace')
            # A reused PID with a different command is never signalled.
            expected=row.get(key+'_marker')
            if not expected or expected not in raw or str(window) not in raw:
                result['actions'].append(key+':IDENTITY_MISMATCH_PRESERVED');continue
            os.kill(pid,signal.SIGTERM);result['actions'].append(key+':TERM')
        results.append(result)
    document=dict(status='RELEASE_REQUESTED',time=datetime.now(timezone.utc).isoformat(),windows=results,
        note='Only this ledger; no files, images or stopped containers deleted. Interrupted windows are not passed.')
    (root/'release-result.json').write_text(json.dumps(document,indent=2)+'\n')
    print(json.dumps(document,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default=str(ROOT));a=parser.parse_args();release(a.root)
