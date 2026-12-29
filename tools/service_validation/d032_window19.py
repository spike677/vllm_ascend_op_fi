"""Shared host argv and exclusive receipt writer for a flat staging directory."""
from pathlib import Path
import json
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
