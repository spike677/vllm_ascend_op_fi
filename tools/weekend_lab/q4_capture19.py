"""Run in a network-disabled, no-device Qwen4 image. Capture before any wheel installation."""
from pathlib import Path
import ctypes
import json
import importlib.metadata as md
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from discover_framework_extract import discover
from framework_image_extract import digest,extract
from target_check18 import inside,read,check,K
OUT=Path('/audit-out')
NAMES=('libhccl.so','libascendcl.so','libopapi.so','liboptiling.so','libnnopbase.so',
       'libaclnn_ops_infer.so','libaclnn_ops_math.so','libaclnn_ops_train.so','libopapi_exe.so',
       'libtorch_npu.so','libascendalog.so','libacl_op_compiler.so','libge_runner.so')
def save(n,v):
    with (OUT/(n+'.json')).open('xb') as f:f.write((json.dumps(v,sort_keys=True,indent=2)+'\n').encode())
def symbols(path):
    raw=subprocess.check_output(['readelf','-W','--dyn-syms',str(path)],timeout=120)
    exports=set()
    for s in raw.decode(errors='replace').splitlines():
        fields=s.split()
        if len(fields)>=8 and fields[4] in ('GLOBAL','WEAK') and fields[6]!='UND':
            exports.add(fields[7].split('@')[0])
    return sorted(exports)

def main(image,manifest,mode):
    check(not list(Path('/dev').glob('davinci*')) and not Path('/dev/devmm_svm').exists(),'EXPOSED')
    abi=read(K/'profiles/qhccl-r1/abi.json')
    if mode=='source':
        plan=discover(image,manifest)
        plan['max_file_bytes']=128*1024**2
        packages=sorted((i.metadata['Name'],i.version) for i in md.distributions()
                        if i.metadata.get('Name') and i.metadata['Name'].lower().replace('-','_') in
                        {'vllm','vllm_ascend','torch','torch_npu','transformers','triton_ascend','numpy'})
        asc=Path('/usr/local/Ascend')
        # Resolve version aliases once. Only collect selected installed libraries, not driver binaries.
        paths={p.resolve() for g in ('*/lib64','*/*/lib64','*/*/*/lib64') for d in asc.glob(g)
               if d.is_dir() and 'driver' not in d.parts for p in d.glob('*.so') if p.name in NAMES and p.is_file()}
        paths.update(Path(s) for s in plan['symbol_files'] if 'libtorch_cpu' not in s)
        paths.add(Path(abi['native']))
        if Path(abi['hccl']).exists():paths.add(Path(abi['hccl']).resolve())
        for root in plan['roots']:
            if root['name']=='vllm_ascend':
                paths.update(p for p in Path(root['path']).glob('*.so') if p.is_file())
        paths={p.resolve() for p in paths}
        for p in paths:
            with p.open('rb') as f:check(f.read(4)==b'\x7fELF',str(p))
        plan['symbol_files']=sorted(set(plan['symbol_files'])|{str(p) for p in paths})
        save('plan',plan)
        result=extract(plan,OUT/'capture')
        libraries={}
        for p in sorted(paths):
            names=symbols(p)
            libraries[str(p)]=dict(sha256=digest(p),bytes=p.stat().st_size,exported=len(names),
                symbols=[s for s in names if s in set(abi['symbols']) or s in ('aclnnQuantMatmulV4','aclnnDynamicQuant','aclnnFusedInferAttentionScore','aclnnMoeDistributeDispatchV2','aclnnMoeDistributeCombineV2')])
        configs={}
        for p in sorted({v.resolve() for g in ['*/version.info','*/*/version.info','*/*/ascend_toolkit_install.info','*/ascend_toolkit_install.info'] for v in asc.glob(g) if v.is_file() and 'driver' not in v.parts}):
            configs[str(p)]=dict(sha256=digest(p),version=[l for l in p.read_text(errors='ignore').splitlines()
                                      if l.lower().startswith(('version=','version_dir=','package_version='))][:4])
        save('source',dict(image=image,repo=manifest,packages=packages,files=len(result['files']),
             sha256=result['archive_sha256'],devices_used=False,native=libraries,cann=configs,
             hccl_path=abi['hccl'],hccl_matches=Path(abi['hccl']).is_file() and digest(Path(abi['hccl']))==abi['hccl_sha256']))
        print('SOURCE_CAPTURE',image,len(result['files']),flush=True)
        return
    check(mode=='preflight','MODE')
    lib=Path(abi['native'])
    check(digest(lib)==abi['sha256'],'KIT_NATIVE')
    deps=subprocess.run(['ldd',str(lib)],capture_output=True,text=True,timeout=45,check=True)
    loaded=ctypes.CDLL(str(lib))
    declared=abi['symbols']
    found=[k for k in declared if getattr(loaded,k,None) is not None]
    native_info=dict(image=image,shim=digest(lib),required=declared,resolved=found,linked=[
        line.split(' (0x')[0].strip() for line in deps.stdout.splitlines()],devices_used=False)
    save('native',native_info)
    check(found==declared and 'not found' not in deps.stdout,'ABI')
    # Unchanged release checker. abi.image is the origin of the frozen shim. The
    # enclosing launcher independently verifies the image actually being tested.
    report=inside('q4')
    report.update(actual_image_id=image,repo_digest=manifest,kit_origin=abi['image'],
        checker_sha256=digest(Path(__file__).with_name('target_check18.py')),
        software={name:md.version(name) for name in ['vllm','vllm-ascend','torch','torch_npu','transformers']})
    save('preflight',report)
    print('PREFLIGHT',image,len(report['rows']),report['status'],flush=True)

if __name__=='__main__':main(*sys.argv[1:])
