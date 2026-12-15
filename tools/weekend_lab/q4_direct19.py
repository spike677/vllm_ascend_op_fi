"""Test framework-ordered extension imports separately from the isolated ELF test."""
from pathlib import Path
import json
import shlex
import subprocess
import sys


def emit(**fields):
    print('DIRECT19='+json.dumps(fields), flush=True)


def probe():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():
        raise RuntimeError('DEVICE')
    import hashlib
    import importlib.util
    import torch
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    path=Path(importlib.util.find_spec('vllm_ascend.vllm_ascend_C').origin)
    emit(extension=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Follow utils.py import order without a hardware-profile override or a forced CDLL load.
    import vllm_ascend.vllm_ascend_C
    emit(imported='vllm_ascend_C')
    import vllm_ascend.meta_registration
    names=('npu_generic_block_sparse_attention','npu_generic_block_sparse_attention_out',
           'npu_generic_block_sparse_attention_metadata')
    emit(imported='meta_registration',schemas={name:[str(v) for v in
        getattr(getattr(torch.ops._C_ascend,name,None),'_schemas',{}).values()] for name in names})


def run(zone):
    from q4_preflight19 import CONFIG,read,check,O,identity,sha
    cfg=read(CONFIG)
    image=cfg['profiles'][zone]['reference_image_id']
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','npu-dual']
    info,=json.loads(subprocess.check_output(ssh+[shlex.join(['docker','image','inspect',image])],timeout=45))
    identity(zone,cfg,info)
    raw=Path(__file__).read_bytes()
    args=['docker','run','--rm','-i','--network=none','--runtime','runc','--cap-drop=ALL','--ulimit','core=0',
          '--cpus=2','--memory=9g','-v','/dev/null:/etc/ld.so.preload:ro',
          '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',image,'bash','-c',
          'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 && exec timeout 250 python -s -P -B - read']
    p=subprocess.run(ssh+[shlex.join(args)],input=raw,capture_output=True,timeout=340)
    rows=[json.loads(l.partition(b'=')[2]) for l in p.stdout.splitlines() if l.startswith(b'DIRECT19=')]
    check(rows and rows[0].get('extension'),p.stderr[-450:])
    loaded=p.returncode==0 and rows[-1].get('imported')=='meta_registration'
    record=dict(events=rows,loaded=loaded,image=image,probe_sha256=sha(raw),exit_code=p.returncode,
        devices_used=False,operator_called=False,qualification_granted=False,hardware_dispatch_verified=False,
        stderr_tail=[] if loaded else p.stderr.decode(errors='replace').splitlines()[-4:])
    file=O/'review19'/('direct-'+zone+'.json')
    blob=(json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
    check(not file.exists() or file.read_bytes()==blob,'REVIEW_DRIFT')
    file.write_bytes(blob)
    print(zone,p.returncode,loaded,record['stderr_tail'],flush=True)
    if not loaded:raise SystemExit(1)


if __name__=='__main__':
    if sys.argv[1]=='read':probe()
    else:run(sys.argv[1])
