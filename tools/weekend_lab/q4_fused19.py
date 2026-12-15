"""No-device inspection of Qwen4 attention and model-specific compiled extensions."""
import hashlib
import json
import shlex
import subprocess as sp
import sys
from pathlib import Path

def digest(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as stream:
        for b in iter(lambda: stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def inspect_ops():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():raise ValueError('DEVICE')
    import torch
    import torch_npu
    import importlib
    import inspect
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    import os
    import importlib.util
    paths=[Path(m.__file__).parent/'lib' for m in (torch,torch_npu)]
    os.environ['LD_LIBRARY_PATH']=':'.join([*(str(p) for p in paths),os.environ.get('LD_LIBRARY_PATH','')])
    names={
        'vllm_ascend.vllm_ascend_C':[],
        'vllm_ascend.ops.triton.qwen4_exp.gate':['qsa_sigmoid_mul_'],
        'vllm_ascend.ops.triton.qwen4_exp.qsa':['pack_qsa_group_indices_npu'],
        'vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope':['triton_split_qkv_rmsnorm_mrope'],
        'vllm_ascend.ops.gbsa':['generic_block_sparse_attention'],
        'vllm_ascend.models.qwen4_exp.qsa_projection_quant':['can_fuse_qsa_qkv_indexer_projection'],
    }
    modules={}
    for name,methods in names.items():
        print('IMPORTING='+name,flush=True)
        data=modules[name]={}
        try:
            origin=importlib.util.find_spec(name).origin
            data.update(file=origin,sha256=digest(origin))
            if origin.endswith('.so'):
                out=sp.run(['ldd',origin],capture_output=True,check=True,text=True,timeout=90).stdout
                data['dependencies']=[s.split(' (0x')[0].strip() for s in out.splitlines()]
                if 'not found' in out:raise ValueError('MISSING_LINK')
                out=sp.run(['readelf','-Ws','--wide',origin],capture_output=True,check=True,timeout=90).stdout
                exports=sorted(set(l.split()[7] for l in out.splitlines() if len(l.split())>=8
                       and l.split()[4] in (b'GLOBAL',b'WEAK') and l.split()[6]!=b'UND'))
                data.update(export_sha256=hashlib.sha256(b'\n'.join(exports)).hexdigest(),exports=len(exports))
                data['status']='STATIC_ELF'
                continue
            m=importlib.import_module(name)
            data['params']={fn:list(inspect.signature(getattr(m,fn)).parameters) for fn in methods}
            data['status']='IMPORTED'
        except Exception as exc:
            data.update(status='UNRESOLVED',reason=type(exc).__name__,message=str(exc).splitlines()[0][:180] if str(exc) else '')
        print('LOADED='+json.dumps(data),flush=True)
    schemas={}
    for ns,k in [('_C_ascend','npu_generic_block_sparse_attention_out'),
                 ('_C_ascend','npu_generic_block_sparse_attention'),
                 ('_C_ascend','npu_generic_block_sparse_attention_metadata'),
                 ('vllm','qwen4_exp_ascend_qsa_sigmoid_mul_')]:
        op=getattr(getattr(torch.ops,ns),k,None)
        schemas[ns+'.'+k]=[str(s) for s in op._schemas.values()] if op else []
    data=dict(ascend_c_import_attempted=False,torch_dependency_dirs=list(map(str,paths)),modules=modules,schemas=schemas,devices_used=False,operator_called=False,qualification_granted=False)
    print('Q4_MODULES='+json.dumps(data),flush=True)

def collect(zone):
    from q4_preflight19 import CONFIG,read,check,O,identity,sha
    cfg=read(CONFIG)
    image=cfg['profiles'][zone]['reference_image_id']
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','npu-dual']
    info,=json.loads(sp.check_output(ssh+[shlex.join(['docker','image','inspect',image])],timeout=45))
    identity(zone,cfg,info)
    raw=Path(__file__).read_bytes()
    cmd=['docker','run','--rm','-i','--network=none','--runtime','runc','--cap-drop=ALL','--ulimit','core=0','--cpus=2','--memory=9g',
         '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
         image,'bash','-c',
         'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 && exec timeout 300 python -I -B - read']
    result=sp.run(ssh+[shlex.join(cmd)],input=raw,capture_output=True,timeout=350)
    if result.returncode:
        print('EXIT',result.returncode)
        print('\n'.join(l[:160] for l in result.stdout.decode(errors='replace').splitlines() if l.startswith(('IMPORTING=','LOADED=','Q4_MODULES='))))
        print(result.stderr[-310:])
        raise SystemExit(1)
    item,=[json.loads(s.partition(b'=')[2]) for s in result.stdout.splitlines() if s.startswith(b'Q4_MODULES=')]
    check(not item['devices_used'] and not item['operator_called'],'SCOPE')
    item.update(image=image,probe_sha256=sha(raw))
    dest=O/'review19'/('operators-'+zone+'.json')
    b=(json.dumps(item,sort_keys=True,indent=2)+'\n').encode()
    check(not dest.exists() or dest.read_bytes()==b,'REVIEW_DRIFT')
    dest.write_bytes(b)
    print(zone,{k:v.get('message',v['status']) for k,v in item['modules'].items()})
    print({k:len(v) for k,v in item['schemas'].items()})

if __name__=='__main__':
    if sys.argv[1]=='read':inspect_ops()
    else:collect(sys.argv[1])
