"""Collect GBSA fallback signatures and device-library dependency metadata, not inference."""
import json
import sys
from pathlib import Path
import hashlib
import shlex
import subprocess as sp

def inspect_image():
    if list(Path('/dev').glob('davinci*')) or Path('/dev/devmm_svm').exists():raise ValueError('DEVICE')
    import importlib.util,inspect
    import torch,torch_npu,vllm_ascend
    ro=Path(vllm_ascend.__file__).parent
    result=dict(image_pythonpath=True,devices_used=False,operator_called=False,qualification_granted=False)
    result['libraries']={}
    for lib in [ro/'libvllm_ascend_kernels.so',ro/'_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so']:
        symbols=sp.check_output(['readelf','--wide','--dyn-syms',str(lib)],timeout=50)
        table=[l.split() for l in symbols.splitlines() if len(l.split())>=8]
        entries=sorted({s[7] for s in table if s[4] in (b'GLOBAL',b'WEAK') and s[6]!=b'UND'})
        queries=[s[7].decode(errors='replace') for s in table if s[6]==b'UND' and b'soc' in s[7].lower()]
        deps=sp.check_output(['ldd',str(lib)],timeout=50,text=True)
        result['libraries'][str(lib)]=dict(sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
            exports=len(entries),export_sha256=hashlib.sha256(b'\n'.join(entries)).hexdigest(),
            soc_imports=queries,dependencies=[l.split(' (0x')[0].strip() for l in deps.splitlines()])
    module='cann_ops_transformer.ops.attention.generic_block_sparse_attention'
    try:
        m=importlib.import_module(module)
        result['gbsa_fallback']=dict(module=module,source=m.__file__,sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
                    params={n:list(inspect.signature(getattr(m,n)).parameters) for n in
                            ('generic_block_sparse_attention','generic_block_sparse_attention_metadata')})
    except Exception as exc:
        result['gbsa_fallback']=dict(module=module,unresolved=type(exc).__name__,reason=str(exc)[:224])
    print('GBSA19='+json.dumps(result),flush=True)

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
    check(result.returncode==0,result.stderr[-580:])
    item,=[json.loads(s.partition(b'=')[2]) for s in result.stdout.splitlines() if s.startswith(b'GBSA19=')]
    item.update(image=image,probe_sha256=sha(raw))
    dest=O/'review19'/('cann-env-'+zone+'.json')
    b=(json.dumps(item,sort_keys=True,indent=2)+'\n').encode()
    check(not dest.exists() or dest.read_bytes()==b,'REVIEW_DRIFT')
    dest.write_bytes(b)
    print(zone,[(k.split('/')[-1],v['exports'],v['soc_imports']) for k,v in item['libraries'].items()])
    print(item['gbsa_fallback'].get('unresolved') or list(item['gbsa_fallback']['params']))

if __name__=='__main__':
    if sys.argv[1]=='read':inspect_image()
    else:collect(sys.argv[1])
