"""Read registered schemas relevant to Qwen4 alternate paths. No device initialization."""
from pathlib import Path
import json
import subprocess
import sys
import shlex

NAMES = ('npu_grouped_matmul','npu_dequant_swiglu_quant','npu_swiglu_group_quant',
         'npu_dynamic_mx_quant','npu_format_cast','npu_moe_finalize_routing',
         'npu_moe_token_permute','npu_moe_token_unpermute','npu_lightning_indexer',
         'npu_sparse_flash_attention','npu_scatter_update_','npu_moe_distribute_dispatch_v2',
         'npu_moe_distribute_combine_v2','npu_quant_matmul','npu_dynamic_quant')

def probe():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():
        raise RuntimeError('NPU_EXPOSED')
    import torch
    import torch_npu
    schemas={}
    for name in NAMES:
        op=getattr(torch.ops.npu,name,None)
        schemas[name]=[str(v) for v in op._schemas.values()] if op else []
    print('SCHEMA19:'+json.dumps(dict(schemas=schemas,torch_npu=torch_npu.__version__,
                source=torch_npu.__file__,devices_used=False,qualification_granted=False)))

def launch(zone):
    from q4_preflight19 import read, CONFIG, identity, O, check, sha
    cfg=read(CONFIG)
    image=cfg['profiles'][zone]['reference_image_id']
    ssh=['ssh','-o','BatchMode=yes','npu-dual']
    info,=json.loads(subprocess.check_output(ssh+[shlex.join(['docker','image','inspect',image])],timeout=60))
    identity(zone,cfg,info)
    raw=Path(__file__).read_bytes()
    cmd=['docker','run','--rm','-i','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=2','--memory=6g',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         '--entrypoint','bash',image,'-c','cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 && exec timeout 190 python -P -B - read']
    p=subprocess.run(ssh+[shlex.join(cmd)],input=raw,capture_output=True,timeout=230)
    check(p.returncode==0,p.stderr[-680:])
    data,=[json.loads(s[9:]) for s in p.stdout.splitlines() if s.startswith(b'SCHEMA19:')]
    data.update(image=image,probe_sha256=sha(raw))
    out=O/'review19'/('extra-schemas-'+zone+'.json')
    b=(json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
    check(not out.exists() or out.read_bytes()==b,'EXISTING_RESULT_DIFFERS')
    out.write_bytes(b)
    print(zone,'found',sum(bool(s) for s in data['schemas'].values()),'no generic schema',[n for n,s in data['schemas'].items() if not s])

if __name__=='__main__':
    if sys.argv[1]=='read':probe()
    else:launch(sys.argv[1])
