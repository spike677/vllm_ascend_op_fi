"""Read-only scan. No reservation or signalling. A failed live scan is never an empty result."""
import json
import subprocess
import sys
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


# Existing shared shell maps six devices but need not have any open.
# Exclude only this exact passive mapping. Require both device checks as well.
PASSIVE='a8eeda3a5db34389fbcc83fdd8cabc99d687ac1db5aa4011a0586f2a9f0ddc4c'
def passive(item,pids):
    if item['Id']!=PASSIVE or item.get('Name')!='/gyl_test' or not pids:return False
    return all((Path('/proc')/str(pid)/'comm').read_text().strip()=='bash' for pid in pids)


def preflight(directory,invoke=subprocess.run):
    try:
        live,gone=inventory(invoke)
        busy=[]
        passive_shells=0
        for item,pids in live:
            if any(d['PathOnHost'] in ('/dev/davinci2','/dev/davinci5')
                   for d in item['HostConfig'].get('Devices') or []):
                if passive(item,pids):passive_shells+=1
                else:busy.append(item['Id'][:12])
        if busy:
            raise RuntimeError('TARGET_DEVICE_ASSIGNED:'+','.join(busy))
        for i in (2,5):
            r=invoke(['fuser','/dev/davinci'+str(i)],capture_output=True,text=True,timeout=10)
            if r.returncode!=1 or (r.stdout+r.stderr).strip():raise RuntimeError('OPEN_DEVICE_OR_SCAN_ERROR:'+str(i))
        return dict(status='OK',checked=len(live),vanished=len(gone),passive_shells=passive_shells)
    except Exception as error:
        alert(directory,error)
        raise
