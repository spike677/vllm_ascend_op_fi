"""Authorized card 2/5 reservation, expiring 2026-12-14 09:00 CST.

Never deletes objects, restarts competitors, or stops a multi-card owner.
"""
import argparse, datetime, json, os, re, signal, subprocess, time
from pathlib import Path

END = datetime.datetime(2026, 12, 14, 1, tzinfo=datetime.timezone.utc).timestamp()
CARDS = {2, 5}

def card_paths(paths):
    return {int(m.group(1)) for p in paths if (m := re.fullmatch(r'/dev/davinci(\d+)', p))}

def owned(item):
    return (item.get('Config', {}).get('Labels') or {}).get('owner') == 'demoncat' or item.get('Name', '').lstrip('/').startswith('dcat-')

def decide(item, observed=()):
    cards = card_paths(d['PathOnHost'] for d in item.get('HostConfig', {}).get('Devices', []) or []) | set(observed)
    if owned(item): return 'OWNED'
    if not cards & CARDS: return 'UNRELATED'
    return 'STOP' if cards <= CARDS else 'MIXED_CARDS_REPORT_ONLY'

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=40, check=True).stdout

def identity(pid):
    p=Path('/proc')/str(pid)
    stat=(p/'stat').read_text(); tail=stat[stat.rfind(')')+2:].split()
    paths=[]
    for fd in (p/'fd').iterdir():
        try: paths.append(os.readlink(fd))
        except FileNotFoundError: pass
    return dict(pid=pid, start_ticks=tail[19], cards=sorted(card_paths(paths)), cgroup=(p/'cgroup').read_text(), comm=(p/'comm').read_text().strip())

def main():
    import fcntl
    ap=argparse.ArgumentParser();ap.add_argument('directory');ap.add_argument('--once',action='store_true');a=ap.parse_args()
    root=Path(a.directory);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'guard.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (root/'guard.pid').write_text(str(os.getpid())+'\n')
    def record(value):
        value['at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    record(dict(event='START',pid=os.getpid(),cards=sorted(CARDS),expires_at=END,restore_competitors=False,delete=False))
    previous=set()
    while time.time()<END and not (root/'STOP').exists():
        try:
            from card_scan import inventory as checked_inventory
            inventory,vanished=checked_inventory()
            if vanished:record(dict(event='EXITED_DURING_SCAN',count=len(vanished)))
            processes=[]
            for p in Path('/proc').iterdir():
                if not p.name.isdigit() or int(p.name)==os.getpid():continue
                try:
                    info=identity(int(p.name))
                    if set(info['cards'])&CARDS:processes.append(info)
                except (FileNotFoundError,ProcessLookupError):pass
            associated=set();seen=set()
            for item,pids in inventory:
                holders=[p for p in processes if item['Id'] in p['cgroup'] or p['pid'] in pids]
                associated.update(p['pid'] for p in holders)
                action=decide(item,{c for p in holders for c in p['cards']})
                if action=='STOP':
                    # Re-read immediately before stopping; IDs are immutable.
                    fresh=json.loads(run(['docker','inspect',item['Id']]))[0]
                    if decide(fresh,{c for p in holders for c in p['cards']})!='STOP':continue
                    run(['docker','stop','-t','15',item['Id']])
                    record(dict(event='STOP_CONTAINER',id=item['Id'],name=item['Name'],image=item['Config']['Image'],image_id=item['Image']))
                elif action=='MIXED_CARDS_REPORT_ONLY':
                    seen.add(item['Id'])
                    if item['Id'] not in previous:record(dict(event=action,id=item['Id'],name=item['Name'],image=item['Config']['Image']))
            for p in processes:
                if p['pid'] in associated:continue
                # Unknown container ownership is not a host process; preserve it.
                if re.search(r'[0-9a-f]{64}',p['cgroup']):
                    seen.add(str(p['pid']))
                    if str(p['pid']) not in previous:record(dict(event='UNKNOWN_CONTAINER_REPORT_ONLY',process=p))
                    continue
                if set(p['cards'])<=CARDS:
                    current=identity(p['pid'])
                    if current!=p:continue
                    os.kill(p['pid'],signal.SIGTERM)
                    record(dict(event='STOP_PROCESS_TERM',process=p))
                    time.sleep(1)
                    try:
                        fresh=identity(p['pid'])
                        if fresh['start_ticks']==p['start_ticks'] and set(fresh['cards']) and set(fresh['cards'])<=CARDS:
                            os.kill(p['pid'],signal.SIGKILL);record(dict(event='STOP_PROCESS_KILL',process=fresh))
                    except (FileNotFoundError,ProcessLookupError):pass
                else:
                    seen.add(str(p['pid']))
                    if str(p['pid']) not in previous:record(dict(event='MIXED_CARDS_PROCESS_REPORT_ONLY',process=p))
            previous=seen
            status=dict(status='RUNNING',pid=os.getpid(),at=datetime.datetime.now(datetime.timezone.utc).isoformat(),expires_at=END,cards=sorted(CARDS),exceptions=sorted(seen))
        except Exception as e:
            from card_scan import alert
            alert(root,e)
            record(dict(event='SCAN_FAILED',error=repr(e)))
            status=dict(status='DEGRADED',pid=os.getpid(),error=repr(e),expires_at=END)
        (root/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        if status['status']=='DEGRADED':raise SystemExit(5)
        if a.once:break
        time.sleep(3)
    record(dict(event='END',pid=os.getpid()))
    (root/'status.json').write_text(json.dumps(dict(status='STOPPED',pid=os.getpid(),expires_at=END))+'\n')

if __name__=='__main__':main()
