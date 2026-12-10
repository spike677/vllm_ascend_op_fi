"""Recompile Native against archived new-image SDK before first device use."""
import json,subprocess,tarfile
from pathlib import Path
from prepare_ca66_v1_no_device import ROOT,IMAGE,remote,sha

def main():
    local=ROOT/'.codex-tmp/p3-native-new-image-20261210';local.mkdir(exist_ok=False)
    source=Path(r'D:/DemonCATPFI/worktrees/p3-daily-20261210/demoncatpfi/fault_injection/native_adapters/postwrite')
    files=sorted(p for p in source.iterdir() if p.suffix in ('.cpp','.h'))
    manifest={p.name:sha(p) for p in files}
    (local/'source-sha.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with tarfile.open(local/'sources.tar.gz','w:gz') as archive:
        for p in files:archive.add(p,arcname='source/'+p.name)
        archive.add(ROOT/'tools/build_native_regions.py',arcname='build_native_regions.py')
    base='/home/dcat-q38-full-20261201/p3-native-new-image-20261210'
    remote('from pathlib import Path;import shutil;assert shutil.disk_usage("/home").free>=10*1024**3;Path('+repr(base)+').mkdir(exist_ok=False)')
    subprocess.run(['scp',str(local/'sources.tar.gz'),'npu-dual:'+base+'/sources.tar.gz'],check=True,capture_output=True)
    inside='''import pathlib,sys,ctypes,json
sys.path.insert(0,'/work')
from build_native_regions import build
roots=[pathlib.Path(p) for p in ('/usr/local/Ascend/ascend-toolkit/latest','/usr/local/Ascend/cann','/usr/local/Ascend/cann/latest')]
roots += sorted(pathlib.Path('/usr/local/Ascend').glob('cann-*'))
sdk=next((p for p in roots if (p/'include/acl/acl.h').is_file()),None)
assert sdk,'CANN_SDK_NOT_FOUND'
r=build('/work/source',sdk,'/work/output')
ctypes.CDLL('/work/output/libdcat_postwrite.so')
(pathlib.Path('/work/output/dlopen.json')).write_text(json.dumps(dict(status='PASSED',npu_calls=0,sdk=str(sdk),image=IMAGE)))
'''.replace('image=IMAGE','image='+repr(IMAGE))
    code='import pathlib,tarfile,hashlib,json,subprocess,time; p=pathlib.Path('+repr(base)+')\n'
    code+='assert hashlib.sha256((p/"sources.tar.gz").read_bytes()).hexdigest()=='+repr(sha(local/'sources.tar.gz'))+'\n'
    code+='tarfile.open(p/"sources.tar.gz").extractall(p,filter="data")\n'
    cmd=['docker','run','--name','dcat-p3-native-new-image-20261210','--network','none','--cpus','2','--memory','3g','--entrypoint','python','-v',base+':/work','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-e','LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/cann/lib64',IMAGE,'-c',inside]
    code+='cmd='+repr(cmd)+'\n(p/"launch.json").write_text(json.dumps(dict(command=cmd,devices=[],image='+repr(IMAGE)+'),indent=2))\n'
    code+='with (p/"build.log").open("wb") as log:r=subprocess.run(cmd,stdout=log,stderr=log,timeout=480)\n'
    code+='(p/"exit.json").write_text(json.dumps(dict(exit_code=r.returncode)))\n'
    code+='print(json.dumps(dict(exit_code=r.returncode)))\n'
    result=json.loads(remote(code))
    subprocess.run(['scp','-r','npu-dual:'+base+'/.',str(local/'originals')],check=True,capture_output=True)
    print(json.dumps(result));assert result['exit_code']==0

if __name__=='__main__':main()
