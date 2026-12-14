"""Launch one Qwen4 trial process. Never select cards by default or stop another task."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess

IMAGE='quay.io/ascend/vllm-ascend:qwen4-35b-a3b'
PIN='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'

def plan(kit,model,evidence,profile,cards,name):
    if not name.startswith('dcat-q4-') or not name.replace('-','').isalnum():
        raise ValueError('NAME')
    if len(set(cards))!=2 or min(cards)<0:
        raise ValueError('DEVICES')
    if not model.is_dir() or evidence.exists() or not evidence.parent.is_dir():
        raise ValueError('FRESH_DIRECTORY_REQUIRED')
    paths=[kit,model,evidence]
    for a in paths:
        for b in paths:
            if (a!=b and a in b.parents) or ':' in str(a)[len(a.drive):]:
                raise ValueError('MOUNT_LAYOUT')
    if len(set(paths))!=3:
        raise ValueError('SAME_DIRECTORY')
    src=kit/'profiles'/profile
    if src.resolve().parent!=kit/'profiles' or src.is_symlink():
        raise ValueError('PROFILE')
    args=json.loads((src/'arguments.json').read_bytes())
    port=int(args[args.index('--port')+1])
    if args[args.index('--host')+1]!='127.0.0.1':
        raise ValueError('HOST')
    cmd=['docker','run','-d','--runtime','runc','--name',name,'--network','host',
         '--cpus','16','--memory','256g','--shm-size','8g']
    for d in ['davinci'+str(i) for i in cards]+['davinci_manager','devmm_svm','hisi_hdc']:
        cmd+=['--device','/dev/'+d]
    for mount in [str(evidence)+':/evidence',str(kit)+':/kit:ro',str(kit/'native')+':/native:ro',
                  str(model)+':/model:ro','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
                  '/usr/local/dcmi:/usr/local/dcmi:ro','/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro',
                  '/dev/null:/etc/ld.so.preload:ro']:
        cmd+=['-v',mount]
    return src,port,cmd+['--entrypoint','bash',PIN,'/kit/q4_service17.sh',*args]

def main():
    p=argparse.ArgumentParser()
    for key in ('kit','model','evidence'):
        p.add_argument(key,type=Path)
    p.add_argument('profile')
    p.add_argument('name')
    p.add_argument('cards',type=int,nargs=2)
    p.add_argument('--start',action='store_true')
    a=p.parse_args()
    kit,model,evidence=[f.resolve() for f in (a.kit,a.model,a.evidence)]
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=kit,check=True)
    src,port,cmd=plan(kit,model,evidence,a.profile,a.cards,a.name)
    print('PORT',port,'ROWS',json.loads((src/'qkv-site.json').read_bytes())['rows'],flush=True)
    if not a.start:
        return
    if subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip()!=PIN:
        raise ValueError('IMAGE')
    with socket.socket() as s:
        s.bind(('127.0.0.1',port))
    shutil.copytree(src,evidence)
    subprocess.run(cmd,check=True)

if __name__=='__main__':
    main()
