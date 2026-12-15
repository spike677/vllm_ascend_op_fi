"""Read hardware profiles explicitly by enum in the installed image, without probing devices."""
import hashlib
import json
from pathlib import Path
import subprocess as sp
import shlex
import sys

def inspect_tables():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():
        raise RuntimeError('NPU_EXPOSED')
    from vllm_ascend.device import hardware_profile as hp
    profiles={}
    for name in ['A2','A3']:
        p=hp.get_hardware_profile(getattr(hp.AscendDeviceType,name))
        caps={f.name for f in hp.HardwareCapability if p.supports(f)}
        profiles[name]={'moe':p.moe_comm_policy.name,'capabilities':sorted(caps),
                        'qsa_hotpath':'QWEN4EXP_QSA_HOTPATH' in caps}
    result=dict(profiles=profiles,source=hp.__file__,sha256=hashlib.sha256(Path(hp.__file__).read_bytes()).hexdigest(),
        explicit_profile_query=True,runtime_dispatch_observed=False,devices_used=False,qualification_granted=False)
    print('HARDWARE_PROFILE19='+json.dumps(result))

def collect(zone):
    from q4_preflight19 import CONFIG,read,check,O,identity,sha
    cfg=read(CONFIG)
    image=cfg['profiles'][zone]['reference_image_id']
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','npu-dual']
    info,=json.loads(sp.check_output(ssh+[shlex.join(['docker','image','inspect',image])],timeout=45))
    identity(zone,cfg,info)
    raw=Path(__file__).read_bytes()
    cmd=['docker','run','--rm','-i','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=2','--memory=7g',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         '--entrypoint','bash',image,'-c',
         'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 && exec timeout 180 python -I -B - read']
    result=sp.run(ssh+[shlex.join(cmd)],input=raw,capture_output=True,timeout=235)
    check(result.returncode==0,result.stderr[-1080:])
    item,=[json.loads(s.partition(b'=')[2]) for s in result.stdout.splitlines() if s.startswith(b'HARDWARE_PROFILE19=')]
    check(not item['devices_used'] and not item['runtime_dispatch_observed'],'SCOPE')
    item.update(image=image,probe_sha256=sha(raw))
    dest=O/'review19'/('profile-'+zone+'.json')
    b=(json.dumps(item,sort_keys=True,indent=2)+'\n').encode()
    check(not dest.exists() or dest.read_bytes()==b,'REVIEW_DRIFT')
    dest.write_bytes(b)
    print(zone,item['sha256'],[(k,v['qsa_hotpath'],v['moe']) for k,v in item['profiles'].items()])

if __name__=='__main__':
    if sys.argv[1]=='read':inspect_tables()
    else:collect(sys.argv[1])
