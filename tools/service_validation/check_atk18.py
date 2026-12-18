"""Match only a running ATK container exclusively using authorized physical cards."""
import json
import re
import subprocess
from pathlib import Path


def run(*args):
    return subprocess.check_output(args, timeout=25).decode()


def active_owners(item, processes, smi):
    host = item['HostConfig']
    if host.get('AutoRemove', True) or host.get('Privileged', True) or not item['State']['Running']:
        return
    name = item['Name'].lstrip('/')
    if not name.lower().startswith(('ptq_', 'atk_', 'atk-')):
        return
    cards = {int(m[1]) for d in host.get('Devices') or []
             if (m := re.fullmatch(r'/dev/davinci(\d+)', d['PathOnHost']))}
    if not cards or not cards <= {2, 5}:
        return
    occupied = [(int(card), int(pid), comm.strip()) for card, pid, comm in re.findall(
        r'\|\s*(\d+)\s+\d+\s*\|\s*(\d+)\s*\|\s*([^|\n]+)\|', smi)]
    rows = re.findall(r'^\s*(\d+)\s+(\d+)\s+(\S+)\s*$', processes, re.M)
    tasks = {int(pid): comm for pid, _, comm in rows}
    if any(comm == 'sqlite_web' and tasks.get(int(parent)) != 'atk' for _, parent, comm in rows):
        return
    if len(tasks) != len(processes.strip().splitlines()) - 1 or set(tasks.values()) - {'atk', 'bash', 'sh', 'tini', 'sleep', 'init', 'timeout', 'sqlite_web'}:
        return
    here = [(card, pid, comm) for card, pid, comm in occupied if pid in tasks]
    if not here or any(card not in cards or comm != 'atk' or tasks[pid] != 'atk' for card, pid, comm in here):
        return
    return dict(name=name, id=item['Id'], cards=sorted(cards), pids=sorted({pid for _, pid, _ in here}))


def candidates():
    ids = run('docker', 'ps', '--no-trunc', '--format', '{{.ID}} {{.Names}}')
    for line in ids.splitlines():
        cid, name = line.split()
        if not name.lower().startswith(('ptq_', 'atk_', 'atk-')):
            continue
        try:
            item, = json.loads(run('docker', 'inspect', cid))
            if item['Id'] != cid or item['Name'] != '/' + name:
                continue
            match = active_owners(item, run('docker', 'top', cid, '-eo', 'pid,ppid,comm'), run('npu-smi', 'info'))
            if match and all(Path('/proc', str(pid), 'comm').read_text().strip() == 'atk' for pid in match['pids']):
                yield match
        except (FileNotFoundError, PermissionError, subprocess.CalledProcessError):
            continue
