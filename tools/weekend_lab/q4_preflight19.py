"""Run Qwen4 S0/S1 in a pinned local ARM64 image without NPU or network."""
import argparse
import io
import json
from pathlib import Path
import re
import shlex
import subprocess as sp
import zipfile

from target_check18 import check, read, sha

D = Path(__file__).resolve().parent
O = D.parents[1]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214'
CONFIG = O/'review19/qwen4-profiles.json'
KIT = O/'field18/q4-field18-f202cd51719e.zip'
REMOTE = '/home/dcat-q38-full-20261201/weekend-20261211/q4-a3-dfbfd027e5f8-1215'
INPUTS = (D/'q4_capture19.py', D/'target_check18.py',
          D.parent/'discover_framework_extract.py', D.parent/'framework_image_extract.py')
STAGE = """
from pathlib import Path
import hashlib,io,shutil,sys,zipfile
def put(base,z):
    names=set()
    for name in z.namelist():
        p=base/name
        if base.resolve() not in p.resolve().parents or p in names or '..' in Path(name).parts:
            raise RuntimeError(name)
        names.add(p)
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(z.read(name))
root=Path(sys.argv[1])
if shutil.disk_usage('/home').free < 17*1024**3:raise RuntimeError('LOW_DISK')
data=sys.stdin.buffer.read()
if hashlib.sha256(data).hexdigest()!=sys.argv[2]:raise RuntimeError('TRANSPORT')
root.mkdir()
(root/'out').mkdir()
with zipfile.ZipFile(io.BytesIO(data)) as z:put(root,z)
zip_path=root/'release.zip'
if hashlib.sha256(zip_path.read_bytes()).hexdigest()!=sys.argv[3]:raise RuntimeError('KIT')
with zipfile.ZipFile(zip_path) as z:put(root/'kit',z)
"""

def identity(zone, config, image):
    cfg = config['profiles'][zone]
    check(image['Id']==cfg['reference_image_id'] and image['Architecture']=='arm64' and image['Os']=='linux','CONFIG')
    if zone=='a3':
        # Offline loads have no RepoDigest. The checked config and all uncompressed
        # layer hashes bind this local image to the ARM64 manifest.
        ref=read(O/'review19/image-q4-a3.json')
        check(ref['config_id']==image['Id'] and ref['arm64_manifest_digest']==cfg['arm64_manifest']
              and ref['rootfs_diff_ids']==image['RootFS']['Layers'],'LAYER_IDENTITY')
    else:
        check(any(s.endswith('@'+cfg['arm64_manifest']) for s in image['RepoDigests']),'MANIFEST')
    return dict(config_id=image['Id'],architecture=image['Architecture'],manifest=cfg['arm64_manifest'],
                repository=image['RepoDigests'],diff_ids=image['RootFS']['Layers'],bytes=image['Size'],
                tag=config['tag'],zip_sha256=config['package'],zone=zone,devices_used=False,
                qualification_granted=False,tools={p.name:sha(p.read_bytes()) for p in INPUTS})

def command(root, audit, mode):
    check(mode in ('source','preflight'),'MODE')
    cmd=['docker','run','--rm','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=4','--memory=12g',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         '-v',root+'/kit:/kit:ro','-v',root+'/kit/native:/native:ro',
         '-v',root+'/audit:/audit:ro','-v',root+'/out:/audit-out']
    args=['timeout','900','python','-P','-B','/audit/q4_capture19.py',audit['config_id'],audit['manifest'],mode]
    return cmd+['--entrypoint','bash',audit['config_id'],'-c',
        'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && exec '+shlex.join(args)]

def run(zone, attempt):
    cfg=read(CONFIG)
    check(sha(KIT.read_bytes())==cfg['package'],'RELEASE_ZIP')
    check(re.fullmatch('r[0-9]+',attempt),'ATTEMPT')
    root=REMOTE+'/'+zone+'-'+attempt
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=20','npu-dual']
    image,=json.loads(sp.check_output(ssh+[shlex.join(['docker','image','inspect',cfg['profiles'][zone]['reference_image_id']])],timeout=55))
    audit=identity(zone,cfg,image)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        z.writestr('release.zip',KIT.read_bytes())
        z.writestr('out/identity.json',json.dumps(audit,sort_keys=True,indent=2)+'\n')
        for p in INPUTS:z.writestr('audit/'+p.name,p.read_bytes())
    data=buf.getvalue()
    sp.run(ssh+[shlex.join(['python3','-c',STAGE,root,sha(data),cfg['package']])],input=data,check=True,timeout=200)
    failed=[]
    for mode in ('source','preflight'):
        print(root,mode,flush=True)
        p=sp.run(ssh+[shlex.join(command(root,audit,mode))],capture_output=True,timeout=960)
        print(p.stdout.decode(errors='replace')[-650:],flush=True)
        if p.returncode:
            print(p.stderr.decode(errors='replace')[-1650:],flush=True)
            failed.append(mode)
    check(not failed,failed)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('zone',choices=('a2','a3'))
    a.add_argument('attempt')
    run(**vars(a.parse_args()))
