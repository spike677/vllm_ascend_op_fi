"""Launch one already prechecked blue trial. Never stop another job or renew a window."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from check_atk18 import candidates, run


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def ready(root, digest, cutoff, now):
    require(re.fullmatch('dcat-blue-1215-service-(?:qprod|qfx)[0-9]+[a-z]+',root.name)
            and root.parent == Path('/home/dcat-q38-full-20261201'), 'DIRECTORY')
    require(type(cutoff) is int and cutoff - now >= 3900, 'CLEANUP_MARGIN')
    check = json.loads((root/'check/state.json').read_bytes())
    require(not (root/'device').exists() and not (root/'bounded.jsonl').exists()
            and check['inputs']==digest==hashlib.sha256((root/'in/inputs.json').read_bytes()).hexdigest()
            and check['phase']=='FINISHED' and not check['devices_used']
            and shutil.disk_usage('/home').free>=10*2**30, 'BOUNDARY')


def health(smi):
    status=re.findall(r'^\|\s+([25])\s+910B4\s*\|\s*([^| ]+)',smi,re.M)
    require(sorted(status)==[('2','OK'),('5','OK')],'NPU_HEALTH_HOLD')


def mapped(root, live, passive):
    for item, pids in live:
        if not any(d['PathOnHost'] in ('/dev/davinci2','/dev/davinci5')
                   for d in item['HostConfig'].get('Devices') or []):
            continue
        if passive(item, pids):
            continue
        name=root.name+'-device'
        labels=item['Config']['Labels'] or {}
        require(item['Name']=='/'+name and labels.get('owner')=='demoncat'
                and labels.get('dcat.task')==name and any(
                    m.get('Destination')=='/evidence' and m.get('Source')==str(root/'device')
                    for m in item['Mounts']), 'CARD_CONFLICT')


def main(identity,cutoff):
    root=Path(__file__).resolve().parent
    ready(root, identity, int(cutoff), time.time())
    sys.path.insert(0,str(root/'in'))
    from card_scan import inventory, passive, preflight
    deadline=time.monotonic()+3600
    with (root/'bounded.jsonl').open('x') as out:
        def record(phase,**data):
            print(json.dumps(dict(time=time.time(),phase=phase,**data)),file=out,flush=True)

        record('begin')
        try:
            smi=run('npu-smi','info')
            health(smi)
            require(all('No running processes found in NPU %s'%i in smi for i in (2,5)), 'BUSY')
            require(preflight(root)['status']=='OK' and next(candidates(),None) is None,'BUSY')
            driver='effects_window.py' if root.name.startswith('dcat-blue-1215-service-qfx') else 'service_window20.py'
            child=subprocess.Popen(['python3','-B',str(root/'in'/driver),'device',identity])
            failure=None
            while child.poll() is None and time.monotonic()<deadline:
                try:
                    health(run('npu-smi','info'))
                    mapped(root, inventory()[0], passive)
                    require(next(candidates(),None) is None,'ATK_CONFLICT')
                except Exception as exc:
                    # The trial checks this marker before each activation and wave.
                    # Its finally block owns clean. Never send a second operation here.
                    if failure is None:
                        failure=str(exc)[:160]
                        record('hold',reason=failure)
                if failure is not None and (root/'device').is_dir():
                    (root/'device/window-hold').touch(exist_ok=True)
                try:
                    child.wait(4)
                except subprocess.TimeoutExpired:
                    pass
            rc=child.wait(120)
            require(failure is None and time.monotonic()<deadline, 'WINDOW_HOLD')
            return rc
        except Exception as exc:
            record('error',reason=str(exc)[:160])
            raise
        finally:
            record('guard_ended')


if __name__=='__main__':
    sys.exit(main(*sys.argv[1:]))
