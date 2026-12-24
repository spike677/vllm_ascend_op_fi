"""One manual, time-bounded blue effects run. The host never signals other jobs."""
from pathlib import Path
import fcntl
import json
import re
import shutil
import socket
import subprocess as sp
import sys
import time

from service_window20 import (BASE, HERE, ROOT, MODEL, PIN, BLUE_MODEL, artifacts, cmd,
                              digest, model_files, preflight, require, wait_for_cards, write)
from replica_resources import private_shm


def health(out, stage):
    raw = sp.check_output(['npu-smi', 'info'], timeout=30)
    (out/(stage+'.txt')).write_bytes(raw)
    text = raw.decode()
    status = re.findall(r'^\|\s+([25])\s+910B4\s*\|\s*([^| ]+)', text, re.M)
    return dict(healthy=len(status)==2 and dict(status)=={'2':'OK','5':'OK'},
                idle=all('No running processes found in NPU %s'%i in text for i in (2,5)))


def run(device, inputs):
    require(ROOT.parent==BASE and ROOT.name.startswith('dcat-blue-1215-service-qfx')
            and HERE.name=='in' and __debug__, 'DIRECTORY')
    source = (HERE/'inputs.json').read_bytes()
    require(digest(source)==inputs, 'INPUTS')
    files = json.loads(source)
    require(set(files)|{'inputs.json','SHA256SUMS'}=={p.name for p in HERE.iterdir()}, 'UNEXPECTED_FILE')
    for name,h in files.items():
        require(name==Path(name).name and not (HERE/name).is_symlink()
                and h==digest((HERE/name).read_bytes()), 'HASH')
    out = ROOT/('device' if device else 'check')
    out.mkdir()
    state = dict(started=time.time(), phase='CHECKING', inputs=inputs, image=PIN,
                 qualification_granted=False, devices_used=device, network='none')
    try:
        actual=sp.check_output(['docker','image','inspect',PIN,'--format','{{.Id}} {{.Architecture}}'])
        require(actual.decode().strip()==PIN+' arm64', 'IMAGE')
        args = cmd(device, out)
        require(args[-2]=='/trial/d032_trial19.sh', 'TEMPLATE')
        args[args.index('--network')+1]='none'
        args[-2]='/trial/effects_entry.sh'
        state['argv']=args
        if device:
            prior=json.loads((ROOT/'check/state.json').read_bytes())
            require(prior['phase']=='FINISHED' and prior['inputs']==inputs, 'PREFLIGHT')
            state['shm_bytes']=private_shm(args,'q4')
            model=model_files(MODEL)
            state['model']=artifacts(MODEL)
            require(state['model']==BLUE_MODEL, 'WEIGHT_IDENTITY')
            require(not (out/'window-hold').exists(),'EFFECT_WINDOW_HOLD')
            wait_for_cards(out,state)
            require(model_files(MODEL)==model, 'MODEL_CHANGED')
            require(all(health(out,'before').values()),'HEALTH_OR_BUSY')
            state['scan']=preflight(out)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',19749))
        state['free']=shutil.disk_usage('/home').free
        require(state['free']>=10*1024**3, 'SPACE')
        require(not (out/'window-hold').exists(),'EFFECT_WINDOW_HOLD')
        state['phase']='RUNNING'
        write(out/'begin.json',state)
        print('RUNNING',flush=True)
        with (out/'trial.log').open('xb') as log:
            state['exit']=sp.run(args, stdout=log, stderr=sp.STDOUT, timeout=3510).returncode
        require(state['exit']==0,'TRIAL_FAILED')
        receipt=json.loads((out/('completed.json' if device else 'precheck.json')).read_bytes())
        require(receipt['qualification_granted'] is False, 'SCOPE')
        state['phase']='FINISHED'
    except BaseException as exc:
        state.update(phase='FAILED',error=str(exc)[:200])
        raise
    finally:
        state.update(finished=time.time(),free_after=shutil.disk_usage('/home').free)
        if device:
            try:
                release=health(out,'after')
                release['removed']=not sp.check_output(['docker','ps','-aq','--filter',
                                                       'name=^/'+ROOT.name+'-device$']).strip()
                release['fuser_clear']=all(r.returncode==1 and not (r.stdout+r.stderr).strip()
                    for r in (sp.run(['fuser','/dev/davinci'+str(i)], capture_output=True,timeout=10)
                              for i in (2,5)))
                state['release']=release
                if not all(release.values()):
                    state['phase']='REVIEW_RELEASE'
            except Exception as exc:
                state.update(phase='REVIEW_RELEASE',release_error=str(exc)[:200])
        write(out/'state.json',state)
        write(out/'files.json',{str(p.relative_to(out)):digest(p.read_bytes())
                                for p in sorted(out.rglob('*')) if p.is_file()})
        print(state['phase'],flush=True)


if __name__=='__main__':
    require(sys.argv[1] in ('precheck','device'), 'COMMAND')
    with (BASE/'.effects-2-5.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1]=='device',sys.argv[2])
