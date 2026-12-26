"""Read-only scan. No reservation or signalling. A failed live scan is never an empty result."""
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from p3_docker_inventory import inspect_listed


def ended(cid, invoke):
    """Require a second daemon observation of this exact container's exit."""
    found,gone=inspect_listed([cid],invoke)
    if gone:
        return gone==[cid]
    item,=found
    state=item['State']
    return item['Id']==cid and state['Status'] in ('exited','dead') and state['Running'] is False


def top(item, invoke=subprocess.run):
    cid=item['Id']
    if item['State']['Status'] in ('exited','dead') and not item['State']['Running']:
        return None
    result=invoke(['docker','top',cid,'-eo','pid'],capture_output=True,text=True,timeout=12)
    if result.returncode:
        if ended(cid,invoke):
            return None
        raise RuntimeError('LIVE_TOP_FAILED:'+cid+':'+result.stderr[:240])
    lines=result.stdout.split()
    if not lines or lines[0]!='PID' or not all(x.isdigit() for x in lines[1:]):
        raise ValueError('INVALID_PID_TABLE:'+cid)
    pids={int(x) for x in lines[1:]}
    # Docker may return a successful, header-only table during --rm.
    # Never interpret a missing live init PID or a changed PID as idle.
    if not pids and item['State']['Running'] is True and item['State']['Pid']>0 and ended(cid,invoke):
        return None
    if item['State']['Pid'] not in pids or 0 in pids:
        raise ValueError('INCOMPLETE_PID_TABLE:'+cid)
    return pids


def inventory(invoke=subprocess.run):
    ids=invoke(['docker','ps','--no-trunc','-q'],check=True,capture_output=True,text=True,timeout=15).stdout.split()
    items,gone=inspect_listed(ids,invoke)
    live=[]
    for item in items:
        pids=top(item,invoke)
        if pids is None:
            gone.append(item['Id'])
        else:
            live.append((item,pids))
    return live,gone


def alert(directory,error):
    msg=json.dumps(dict(status='DEGRADED',error=str(error)[:420],action='STOP_NEW_WINDOWS'))
    print('CARD_SCAN_ALERT '+msg,file=sys.stderr,flush=True)
    with (Path(directory)/'card-alerts.jsonl').open('a') as f:
        f.write(msg+'\n')


CARDS = (2, 5)


def mapped(item):
    config = item['HostConfig']
    paths = {d['PathOnHost'] for d in config.get('Devices') or ()}
    paths.update(m['Source'] for m in item.get('Mounts') or ())
    return [n for n in CARDS if config.get('Privileged') or '/dev' in paths
            or '/dev/davinci'+str(n) in paths]


def descriptors(pids):
    """Check actual character devices, including aliases inside other namespaces."""
    devices = {os.stat('/dev/davinci'+str(n)).st_rdev:n for n in CARDS}
    if len(devices) != 2 or 0 in devices:
        raise ValueError('DEVICE_IDENTITY')
    holders = {n:set() for n in CARDS}
    for pid in pids:
        try:
            with os.scandir('/proc/'+str(pid)+'/fd') as entries:
                for entry in entries:
                    try:
                        info = entry.stat()
                    except (FileNotFoundError,ProcessLookupError):
                        continue
                    if stat.S_ISCHR(info.st_mode) and info.st_rdev in devices:
                        holders[devices[info.st_rdev]].add(pid)
        except (FileNotFoundError,ProcessLookupError):
            continue
    return holders


def fusers(n,invoke):
    r=invoke(['fuser','/dev/davinci'+str(n)],capture_output=True,text=True,timeout=12)
    if r.returncode==1 and not (r.stdout+r.stderr).strip():
        return set()
    pids=r.stdout.split()
    if r.returncode or not pids or not all(x.isdigit() for x in pids):
        raise RuntimeError('OPEN_DEVICE_OR_SCAN_ERROR:'+str(n))
    return set(map(int,pids))


def metrics(text,n):
    head=re.findall(r'^\|\s*'+str(n)+r'\s+910B4\s*\|\s*(\S+)[^\n]*\n([^\n]+)',text,re.M)
    if len(head)!=1:
        raise RuntimeError('NPU_STATUS:'+str(n))
    health,memory=head[0]
    hbm,=re.findall(r'(\d+)\s*/\s*32768\b',memory)
    idle=bool(re.search(r'No running processes found in NPU '+str(n)+r'\b',text))
    rows=re.findall(r'^\|\s*'+str(n)+r'\s+0\s*\|\s*(\d+)\s*\|',text,re.M)
    if idle==bool(rows):
        raise RuntimeError('NPU_PROCESS_TABLE:'+str(n))
    return dict(healthy=health=='OK',idle=idle,hbm_mib=int(hbm),memory=memory.strip(),
                processes=sorted(set(map(int,rows))))


def in_container(pid, cid, proc=Path('/proc')):
    """Docker cgroup v1, cgroupfs or v2 systemd. Never match a short ID."""
    if not cid or not re.fullmatch('[0-9a-f]{64}', cid):
        return False
    try:
        lines=(proc/str(pid)/'cgroup').read_text().splitlines()
    except (FileNotFoundError,ProcessLookupError):
        return False
    names={cid,'docker-'+cid+'.scope'}
    return any(names.intersection(line.split(':',2)[-1].split('/')) for line in lines)


def snapshot(invoke=subprocess.run, *, owner=None, inspect_fds=descriptors,
             member=in_container,
             seen_owned=(), alive=lambda pid: (Path('/proc')/str(pid)).is_dir()):
    """A static grant is not a reservation. Exempt only the exact owned Docker ID."""
    raw=invoke(['npu-smi','info'],check=True,capture_output=True,text=True,timeout=20).stdout
    cards={n:metrics(raw,n) for n in CARDS}
    opened={n:fusers(n,invoke) for n in CARDS}
    live,gone=inventory(invoke)
    ours=set()
    cid=None
    containers=[]
    for item,pids in live:
        if owner and (owner(item) if callable(owner) else item['Id']==owner):
            if ours:
                raise ValueError('AMBIGUOUS_WINDOW_OWNER')
            ours=set(pids)
            cid=item["Id"]
            continue
        handles=inspect_fds(pids)
        for n in CARDS:
            opened[n].update(handles[n])
        grants=mapped(item)
        if grants or any(handles.values()):
            containers.append(dict(name=item['Name'],id=item['Id'],cards=grants,
                                   open_count=sum(map(len,handles.values())),pids=pids))
    # docker top is a snapshot, not a complete list of short-lived workers.
    # Only exact live cgroup matches can extend ownership; prior PIDs are audit only.
    def match(pids):
        if cid:
            ours.update(pid for pid in pids-ours if member(pid,cid))
    via_top=ours.copy()
    compute={pid for c in cards.values() for pid in c['processes']}
    match(compute.union(*opened.values()))
    stale=set()
    # An open foreign descriptor is conclusive. For SMI-only rows confirm
    # persistence after a second sample, including processes born between polls.
    if owner and compute-ours and not set().union(*opened.values())-ours:
        time.sleep(.25)
        again=invoke(['npu-smi','info'],check=True,capture_output=True,text=True,timeout=20).stdout
        latest={n:metrics(again,n) for n in CARDS}
        repeated={pid for c in latest.values() for pid in c['processes']}
        match(compute | repeated)
        stale={pid for pid in (compute | repeated)-ours if not alive(pid)}
        for n,current in latest.items():
            card=cards[n]
            card['healthy'] &= current['healthy']
            card['idle'] &= current['idle']
            card['processes']=sorted(set(card['processes']) | set(current['processes']))
    for n,card in cards.items():
        foreign=sorted((opened[n] | (set(card['processes'])-stale))-ours)
        card.update(open_pids=sorted(opened[n]),no_open_device=not opened[n],
                    foreign=foreign,open_count=len(opened[n]),
                    mapped=[v['name'] for v in containers if n in v['cards']],
                    available=card['healthy'] and card['idle'] and not opened[n] and card['hbm_mib']<4096)
    conflict={pid for c in cards.values() for pid in c['foreign']}
    passive=[]
    for item in containers:
        pids=item.pop('pids')
        if not item['open_count'] and not pids.intersection(conflict):
            passive.append(item)
    return dict(cards=cards,checked=len(live),vanished=len(gone),
                passive_mapped_containers=passive,foreign_pids=sorted(conflict),
                cgroup_owned_pids=sorted(ours-via_top),expired_smi_pids=sorted(stale),expired_own_pids=sorted(stale.intersection(seen_owned)))


def monitor(directory, owner, *, scan=snapshot, **kwargs):
    """Latch a hold on real contention or lost visibility. The trial owns clean."""
    hold=Path(directory)/'window-hold'
    if hold.exists():
        raise RuntimeError('EFFECT_WINDOW_HOLD')
    try:
        report=scan(owner=owner,**kwargs)
        if report['foreign_pids']:
            raise RuntimeError('DEVICE_CONFLICT:'+str(report['foreign_pids']))
        if not all(c['healthy'] for c in report['cards'].values()):
            raise RuntimeError('NPU_HEALTH_HOLD')
        return report
    except Exception:
        if hold.parent.is_dir():
            hold.touch(exist_ok=True)
        raise


def preflight(directory,invoke=subprocess.run):
    try:
        result=snapshot(invoke)
        if not all(c['available'] for c in result['cards'].values()):
            raise RuntimeError('OPEN_DEVICE_OR_SCAN_ERROR:'+str(result['foreign_pids']))
        return dict(result,status='OK')
    except Exception as error:
        alert(directory,error)
        raise
