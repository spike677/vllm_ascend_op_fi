"""Record an isolated extension load (distinct from the release install check)."""
from pathlib import Path
import json
import subprocess as sp
import shlex
import sys


def probe():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():raise ValueError('DEVICE')
    import ctypes, os, importlib.util, hashlib
    import torch, torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    root=Path(importlib.util.find_spec('vllm_ascend.vllm_ascend_C').origin).parent
    def log(**fields):print('EXT19='+json.dumps(fields),flush=True)
    files=[root/'libvllm_ascend_kernels.so',
           root/'_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so']
    log(files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},
        scope='isolated library initialization')
    for lib in ['libascendcl.so','libregister.so','libplatform.so','libopapi.so','libruntime.so',str(files[0])]:
        log(loading=lib)
        ctypes.CDLL(lib)
        log(opened=lib)
    log(loading='vllm_ascend.vllm_ascend_C')
    import vllm_ascend.vllm_ascend_C
    schemas={}
    for op in ('npu_generic_block_sparse_attention','npu_generic_block_sparse_attention_out',
               'npu_generic_block_sparse_attention_metadata'):
        present=getattr(torch.ops._C_ascend,op,None)
        schemas[op]=[str(s) for s in present._schemas.values()] if present else []
    log(opened='vllm_ascend.vllm_ascend_C',schemas=schemas)


def collect(zone):
    from q4_preflight19 import CONFIG,read,check,O,identity,sha
    cfg=read(CONFIG)
    image=cfg['profiles'][zone]['reference_image_id']
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','npu-dual']
    info,=json.loads(sp.check_output(ssh+[shlex.join(['docker','image','inspect',image])],timeout=45))
    identity(zone,cfg,info)
    raw=Path(__file__).read_bytes()
    cmd=['docker','run','--rm','-i','--network=none','--runtime','runc','--cap-drop=ALL','--ulimit','core=0',
         '--cpus=2','--memory=9g','-v','/dev/null:/etc/ld.so.preload:ro',
         '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',image,'bash','-c',
         'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 && exec timeout 250 python -s -P -B - read']
    result=sp.run(ssh+[shlex.join(cmd)],input=raw,capture_output=True,timeout=345)
    rows=[json.loads(s.partition(b'=')[2]) for s in result.stdout.splitlines() if s.startswith(b'EXT19=')]
    check(rows and 'files' in rows[0],result.stderr[-450:])
    item=dict(events=rows,image_pythonpath=True,image=image,probe_sha256=sha(raw),exit_code=result.returncode,
              devices_used=False,operator_called=False,qualification_granted=False,
              stderr_tail=[] if not result.returncode else result.stderr.decode(errors='replace').splitlines()[-3:])
    item['loaded']=result.returncode==0 and rows[-1].get('opened')=='vllm_ascend.vllm_ascend_C'
    dest=O/'review19'/('extension-'+zone+'.json')
    b=(json.dumps(item,sort_keys=True,indent=2)+'\n').encode()
    check(not dest.exists() or dest.read_bytes()==b,'REVIEW_DRIFT')
    dest.write_bytes(b)
    print(zone,item['exit_code'],str(rows[-1])[:165],item['stderr_tail'])
    if not item['loaded']:raise SystemExit(1)


if __name__=='__main__':
    if sys.argv[1]=='read':probe()
    else:collect(sys.argv[1])
