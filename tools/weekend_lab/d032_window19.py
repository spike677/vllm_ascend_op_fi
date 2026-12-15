"""One bounded blue A2 development run. No listening port and no other job control."""
from pathlib import Path
import json
import os
import shutil
import subprocess as sp
import sys
import time
from q4_field17 import PIN,BLUE_MODEL,digest,artifacts,require
from card_scan import preflight

BASE=Path('/home/dcat-q38-full-20261201')
MODEL=BASE/'qwen4-s0-20261208/model'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def write(p,data):
    with p.open('x') as f:json.dump(data,f,indent=2,sort_keys=True)


def cmd(offline,out,followup=False):
    name=ROOT.name+('-device' if offline else '-check')
    args=['docker','run','--rm','--runtime','runc','--name',name,'--label','owner=demoncat',
          '--label','dcat.task='+name,'--network','host' if offline else 'none',
          '--cpus','16' if offline else '4','--memory','256g' if offline else '12g','--shm-size','8g',
          '--ulimit','core=0','-v',str(HERE)+':/trial:ro','-v',str(out)+':/evidence',
          '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v','/dev/null:/etc/ld.so.preload:ro']
    if offline:
        for dev in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:
            args+=['--device','/dev/'+dev]
        for mount in [str(MODEL)+':/model:ro','/usr/local/dcmi:/usr/local/dcmi:ro',
                      '/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro']:
            args+=['-v',mount]
    else:args+=['--cap-drop=ALL','-v',str(MODEL)+':/model:ro']
    return args+['--entrypoint','bash',PIN,'/trial/d032_trial19.sh','--followup' if followup else ('--offline' if offline else '--imports')]


def run(offline):
    require(ROOT.parent==BASE and ROOT.name.startswith('dcat-blue-1215-d032-') and HERE.name=='in','DIRECTORY')
    input_hash=digest((HERE/'inputs.json').read_bytes())
    require(input_hash==sys.argv[2] and __debug__,'INPUTS')
    for name,h in json.loads((HERE/'inputs.json').read_bytes()).items():
        require(Path(name).name==name and digest((HERE/name).read_bytes())==h,'FILES')
    out=ROOT/('device' if offline else 'check')
    out.mkdir()
    data=dict(phase='CHECKING',started=time.time(),free=shutil.disk_usage('/home').free,image=PIN,
              inputs=input_hash,qualification_granted=False,offline=offline)
    try:
        require(data['free']>=10*1024**3,'SPACE')
        require(sp.check_output(['docker','image','inspect',PIN,'--format','{{.Id}}']).decode().strip()==PIN,'IMAGE')
        if offline:
            state=json.loads((ROOT/'check/state.json').read_bytes())
            require(state['phase']=='FINISHED' and state['inputs']==input_hash,'PREFLIGHT')
            data['model']=artifacts(MODEL)
            require(data['model']==BLUE_MODEL,'MODEL_DRIFT')
            before=sp.check_output(['npu-smi','info']).decode()
            (out/'before.txt').write_text(before)
            require(all('No running processes found in NPU %s'%i in before for i in (2,5)),'BUSY')
            data['scan']=preflight(out)
        data['followup']=sys.argv[1]=='followup'
        data['phase']='RUNNING'
        write(out/'begin.json',data)
        with (out/'trial.log').open('xb') as f:
            r=sp.run(cmd(offline,out,data['followup']),stdout=f,stderr=sp.STDOUT,timeout=1740)
        data['exit']=r.returncode
        require(r.returncode==0,'TRIAL_FAILED')
        result=json.loads((out/('completed.json' if offline else 'precheck.json')).read_bytes())
        require(not result['qualification_granted'],'BOUNDARY')
        data['phase']='FINISHED'
    except BaseException as error:
        data.update(phase='FAILED',error=str(error)[:214])
        raise
    finally:
        data.update(finished=time.time(),free_after=shutil.disk_usage('/home').free)
        if offline:(out/'after.txt').write_bytes(sp.check_output(['npu-smi','info']))
        write(out/'state.json',data)
        write(out/'files.json',{p.name:digest(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file()})
        print(data['phase'],flush=True)


if __name__=='__main__':
    require(sys.argv[1] in ('precheck','device','followup'),'COMMAND')
    run(sys.argv[1] in ('device','followup'))
