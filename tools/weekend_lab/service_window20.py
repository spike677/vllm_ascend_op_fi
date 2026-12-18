"""One isolated service. Verify immutable inputs and model, then bound the lifetime."""
from d032_window19 import BASE, HERE, ROOT, MODEL, BLUE_MODEL, PIN, artifacts, cmd, write, require, digest, preflight
import json
import shutil
from pathlib import Path
import socket
import re
import subprocess as sp
import sys
import time


A3_PINS = {'q4-a3': 'sha256:c2e4c4ea65808d9eca20df82660abedc4256c75f794a438ce92eb91f6dc09f49',
           'v41-a3': 'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c'}
V41_PIN = 'sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1'
V41_CONFIG = {'config.json':'5513c7f49b4bc3d5bb51619171e3ba710a71532a5cf7084b3c7ca6df6af656da',
              'quant_model_description.json':'09fe943ab18c0bef32d3795e2d7359ae7fab5285f0ad83cf2de2b99fc1c55afa'}


V41_TOKENIZER = {"tokenizer.json":"c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b","tokenizer_config.json":"6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"}


def micro(*, images=False):
    source = BASE/'dcat-blue-1214-v41-dsmass-r3'
    target = ROOT/'micro'
    target.mkdir(exist_ok=True)
    wanted = dict(V41_CONFIG, **(V41_TOKENIZER if images else {}))
    for name,h in wanted.items():
        original = (HERE if name in V41_TOKENIZER else source)/name
        require(not original.is_symlink() and digest(original.read_bytes()) == h, 'MICRO_SOURCE')
        p = target/name
        if not p.exists():
            with p.open('xb') as f:
                f.write(original.read_bytes())
        require(not p.is_symlink() and digest(p.read_bytes()) == h, 'MICRO_CONFIG')
    require({p.name for p in target.iterdir()} == set(wanted), 'MICRO_EXTRA_FILE')
    return target


def model_files(root):
    # Retain the same artifacts while waiting for the independent resource guard.
    files={}
    for p in root.rglob('*'):
        require(not p.is_symlink(),'LINKED_ARTIFACT')
        if p.is_file():
            s=p.stat()
            files[p.relative_to(root)]=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    return files


def wait_for_cards(out, state, *, budget=60, clock=time.monotonic, sleep=time.sleep):
    """A mapping can be assigned during the weight hash. Never signal a process here."""
    from card_scan import inventory, passive, alert
    started=clock()
    deadline=started+budget
    scans=0
    try:
        while clock()<deadline:
            scans+=1
            live,_=inventory()
            busy=any(any(d['PathOnHost'] in ('/dev/davinci2','/dev/davinci5')
                         for d in item['HostConfig'].get('Devices') or [])
                     and not passive(item,pids) for item,pids in live)
            if not busy and clock()<deadline:
                return
            sleep(max(0,min(2,deadline-clock())))
        raise RuntimeError('MAPPING_WAIT_TIMEOUT')
    except Exception as error:
        alert(out,error)
        raise
    finally:
        state['mapping_wait']=dict(scans=scans,seconds=round(clock()-started,3))


def run(device, inputs):
    require(ROOT.parent == BASE and ROOT.name.startswith('dcat-blue-1215-service-') and
            HERE.name == 'in' and __debug__, 'SERVICE_DIRECTORY')
    description = (HERE/'inputs.json').read_bytes()
    require(inputs == digest(description), 'INPUTS')
    for name, h in json.loads(description).items():
        require(name == Path(name).name and digest((HERE/name).read_bytes()) == h, 'FILES')
    profile = json.loads((HERE/'profile.json').read_bytes())
    variant = profile['model']
    operation = profile['operation']
    require(operation=='dedicated-visual' and variant in ('q4','v41') or
            operation=='image-discovery' and variant in ('q4','v41') or
            operation in ('roles','roles-measure','roles-load') and variant in ('q4','v41') or
            operation in ('roles-long','roles-long-measure','roles-long-load') and variant=='v41' or
            operation in ('plain','sweep') or operation=='admission' and variant in ('q4','v41') or operation in ('load','admission-load') and variant=='q4' or
            operation in ('multi','multi-measure','multi-plain','multi-load') and variant=='v41','OPERATION')
    require(variant in ('q4', 'v41') or (variant in A3_PINS and not device), 'MODEL_PROFILE')
    is_v41 = variant.split('-')[0] == 'v41'
    pin = A3_PINS.get(variant, V41_PIN if is_v41 else PIN)
    out = ROOT/('device' if device else 'check')
    out.mkdir()
    state = dict(started=time.time(), phase='CHECKING', inputs=inputs, devices_used=device, image=pin,
                 qualification_granted=False, free=shutil.disk_usage('/home').free)
    try:
        require(state['free'] >= 10*1024**3, 'SPACE')
        actual = sp.check_output(['docker', 'image', 'inspect', pin, '--format', '{{.Id}}'])
        require(actual.decode().strip() == pin, 'IMAGE')
        model = micro(images=operation in ('image-discovery','dedicated-visual')) if is_v41 else MODEL
        if device:
            check = json.loads((ROOT/'check/state.json').read_bytes())
            require(check['phase'] == 'FINISHED' and check['inputs'] == inputs, 'PREFLIGHT')
            files = model_files(model)
            state['model'] = dict(V41_CONFIG, **(V41_TOKENIZER if operation in ('image-discovery','dedicated-visual') else {})) if is_v41 else artifacts(model)
            require(is_v41 or state['model'] == BLUE_MODEL, 'MODEL_DRIFT')
            wait_for_cards(out,state)
            require(model_files(model)==files,'MODEL_CHANGED_WHILE_WAITING')
            require(shutil.disk_usage('/home').free >= 10*1024**3,'SPACE')
            before = sp.check_output(['npu-smi', 'info']).decode()
            (out/'before.txt').write_text(before)
            require(all('No running processes found in NPU %s'%i in before for i in (2, 5)), 'BUSY')
            readings=re.findall(r'^\|\s+([25])\s+910B4\s*\|\s*([^| ]+)',before,re.M)
            require(len(readings)==2 and dict(readings)=={'2':'OK','5':'OK'},'NPU_HEALTH')
            state['scan'] = preflight(out)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 19731 if is_v41 else 19729))
        args = cmd(device, out)
        if not is_v41 and operation in ('image-discovery','dedicated-visual') and 'replica_cold.py' in json.loads(description):
            from replica_resources import private_shm
            state['shm_bytes'] = private_shm(args, variant)
        require(args[-2] == '/trial/d032_trial19.sh', 'CONTAINER_TEMPLATE')
        if operation == 'dedicated-visual':
            require({'replica_cold.py','dedicated_trial.py','dedicated_entry.sh'} <= set(json.loads(description))
                    and not (HERE/'ep-observation').exists() and variant in ('q4','v41'),'DEDICATED_INPUTS')
            args[-2] = '/trial/dedicated_entry.sh'
        elif operation == 'image-discovery':
            require('discovery_entry.sh' in json.loads(description)
                    and not (HERE/'service_trial20.sh').exists(), 'DISCOVERY_ISOLATION')
            args[-2] = '/trial/discovery_entry.sh'
        else:
            args[-2] = '/trial/service_trial20.sh'
        args[args.index(PIN)] = pin
        if is_v41:
            args[args.index(str(MODEL)+':/model:ro')] = str(model)+':/model:ro'
        args.extend([variant.split('-')[0],operation])
        state['phase'] = 'RUNNING'
        write(out/'begin.json', state)
        with (out/'trial.log').open('xb') as log:
            rc = sp.run(args, stdout=log, stderr=sp.STDOUT, timeout=3510).returncode
        state['exit'] = rc
        require(rc == 0, 'SERVICE_PROBE_FAILED')
        result = json.loads((out/('completed.json' if device else 'precheck.json')).read_bytes())
        require(not result['qualification_granted'], 'BOUNDARY')
        state['phase'] = 'FINISHED'
    except BaseException as exc:
        state.update(phase='FAILED', error=str(exc)[:200])
        raise
    finally:
        state.update(finished=time.time(), free_after=shutil.disk_usage('/home').free)
        if device:
            (out/'after.txt').write_bytes(sp.check_output(['npu-smi', 'info']))
        write(out/'state.json', state)
        write(out/'files.json', {str(p.relative_to(out)): digest(p.read_bytes())
                                for p in sorted(out.rglob('*')) if p.is_file()})
        print(state['phase'], flush=True)


if __name__ == '__main__':
    require(sys.argv[1] in ('precheck', 'device'), 'COMMAND')
    run(sys.argv[1] == 'device', sys.argv[2])
