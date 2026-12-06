"""Exclusive-use check for cards 2/5; never stop another container."""
import datetime
import json
import pathlib
import stat
import subprocess


def holders():
    devices = {pathlib.Path('/dev/davinci'+str(n)).stat().st_rdev: n for n in (2, 5)}
    result = []
    for process in pathlib.Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            cgroup = (process/'cgroup').read_text()
            opened = set()
            for fd in (process/'fd').iterdir():
                try:
                    info = fd.stat()
                    if stat.S_ISCHR(info.st_mode) and info.st_rdev in devices:
                        opened.add(devices[info.st_rdev])
                except (FileNotFoundError, ProcessLookupError):
                    pass
            if opened:
                result.append(dict(pid=int(process.name), cards=sorted(opened), cgroup=cgroup))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return result


def isolate(root, own_name, run=subprocess.run, scan=holders):
    """Keep the historical caller API, with strictly observation-only behavior."""
    listed = run(['docker', 'ps', '-aq', '--no-trunc', '--filter', 'name=^/'+own_name+'$'],
                 capture_output=True, text=True, timeout=15)
    if listed.returncode:
        raise RuntimeError('CARD_OWN_CONTAINER_LOOKUP_FAILED')
    ids = listed.stdout.split()
    if len(ids) > 1:
        raise RuntimeError('CARD_OWN_CONTAINER_AMBIGUOUS')
    own_id = None
    if ids:
        checked = run(['docker', 'inspect', ids[0]], capture_output=True, text=True, timeout=15)
        if checked.returncode:
            raise RuntimeError('CARD_OWN_CONTAINER_INSPECTION_FAILED')
        rows = json.loads(checked.stdout)
        if len(rows) != 1 or rows[0]['Name'] != '/'+own_name or rows[0]['Id'] != ids[0]:
            raise RuntimeError('CARD_OWN_CONTAINER_IDENTITY_UNPROVEN')
        own_id = rows[0]['Id']
    observed = scan()
    foreign = [r for r in observed if own_id is None or own_id not in r['cgroup']]
    value = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 event='FOREIGN_CARD_HOLDER_PRESERVED' if foreign else 'OBSERVE_ONLY_CHECK_PASSED',
                 policy='NEVER_STOP_OTHERS', cards=[2, 5], own_container=own_name,
                 holders=observed, foreign_holders=foreign, stopped_containers=[])
    with (pathlib.Path(root)/'isolation.jsonl').open('a') as stream:
        stream.write(json.dumps(value)+'\n')
    if foreign:
        raise RuntimeError('FOREIGN_CARD_HOLDER_PRESERVED:'+','.join(str(r['pid']) for r in foreign))
    return value
