"""Build row38 B in the deployment image; never copy an A2 binary to A3."""
import argparse,hashlib,json,platform,subprocess
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(out,cann):
    source=Path(__file__).with_name('hccl_quant.cpp');out.mkdir(parents=True,exist_ok=True)
    library=out/'libblue_hccl_quant.so';includes=cann/'aarch64-linux/include';libs=cann/'aarch64-linux/lib64'
    assert cann.resolve().name=='cann-9.1.0','CANN_9_1_BUILD_REQUIRED'
    command=['g++','-std=c++17','-shared','-fPIC','-O2','-fno-fast-math','-I'+str(includes),str(source),'-L'+str(libs),'-Wl,-rpath,'+str(libs),'-lascendcl','-ldl','-o',str(library)]
    subprocess.run(command,check=True)
    record=dict(schema='blue.row38.native_build.v1',architecture=platform.machine(),compiler=subprocess.check_output(['g++','--version'],text=True),command=command,
        source=dict(file=source.name,sha256=sha(source)),library=dict(file=library.name,bytes=library.stat().st_size,sha256=sha(library)),
        cann_root=str(cann.resolve()),dependencies={name:dict(path=str((libs/name).resolve()),sha256=sha(libs/name)) for name in ['libhccl.so','libascendcl.so']})
    (out/'native-build.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cann',type=Path,default=Path('/usr/local/Ascend/cann-9.1.0'));a=p.parse_args();build(a.out,a.cann)
