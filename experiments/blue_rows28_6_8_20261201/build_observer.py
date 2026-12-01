"""Compile the unchanged existing observer against actual installed SDK headers."""
from pathlib import Path
import hashlib,json,subprocess

if __name__=='__main__':
    base=Path('/usr/local/Ascend/cann/aarch64-linux/pkg_inc')
    includes=['-I/usr/local/Ascend/cann/aarch64-linux/include','-I'+str(base)]+[
        '-I'+str(p) for p in sorted(base.iterdir()) if p.is_dir()]
    source=Path('/source/demo/runtime_observer.cpp');output=Path('/evidence/libobserver.so')
    cmd=['g++','-std=c++17','-shared','-fPIC','-O2','-DDCAT_OBSERVE_ACL_HOST_ARGS',*includes,str(source),'-ldl','-o',str(output)]
    r=subprocess.run(cmd,capture_output=True,text=True)
    record=dict(command=cmd,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,
        compiler=subprocess.check_output(['g++','--version'],text=True),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        headers={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'runtime/runtime/kernel.h',base/'runtime/runtime/base.h']})
    if r.returncode==0:record['library_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    Path('/evidence/observer-build.json').write_text(json.dumps(record,indent=2))
    if r.returncode:print(r.stderr)
    raise SystemExit(r.returncode)
