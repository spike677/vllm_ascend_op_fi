"""Upload and verify the authorized daily candidate in both images without devices."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
from prepare_ca66_v1_no_device import ROOT,BASE,IMAGE,remote,sha


def main(revision,attempt='r1'):
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    assert json.loads((candidate/'cpu.json').read_bytes())['status']=='PASSED'
    base='/home/dcat-q38-full-20261201/'+revision+('-daily-install-'+attempt if attempt!='r1' else '')
    files={'input.tar.gz':candidate/'input.tar.gz'}
    if attempt == 'r2':
        files.update({'test-fixtures.tar.gz':candidate/'test-fixtures.tar.gz',
                      'run_installed.py':ROOT/'tools/run_daily_installed.py'})
    elif attempt in ('r3','r4'):
        files['daily_image_checks.py']=ROOT/'tools/daily_image_checks.py'
        if revision.startswith('p3-core-'):
            files['daily_image_checks.py']=ROOT/'tools/p3_core_image_checks.py'
            files['base_daily_image_checks.py']=ROOT/'tools/daily_image_checks.py'
    else:
        assert attempt=='r1','UNKNOWN_CHECK_ATTEMPT'
    hashes={n:sha(p) for n,p in files.items()}
    remote('import pathlib,shutil; assert shutil.disk_usage("/home").free>=10*1024**3; pathlib.Path('+repr(base)+').mkdir(exist_ok=False)')
    for n,p in files.items():subprocess.run(['scp',str(p),'npu-dual:'+base+'/'+n],check=True,capture_output=True)
    remote('import pathlib,hashlib,json,tarfile; p=pathlib.Path('+repr(base)+'); h='+repr(hashes)+'\n'
           'for n,s in h.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==s,n\n'
           '(p/"upload-sha.json").write_text(json.dumps(h,indent=2)); (p/"candidate").mkdir(); tarfile.open(p/"input.tar.gz").extractall(p/"candidate",filter="data")')
    old=json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-026/launch.json').read_bytes())['command']
    old_image=next(x for x in old if x.startswith('sha256:'))
    extra=[old[i+1] for i,arg in enumerate(old[:-1]) if arg=='-v' and '/usr/local/Ascend/' in old[i+1].split(':')[1] and '/driver' not in old[i+1].split(':')[1]]
    def check(name,image):
        target=base+'/'+name;local=candidate/('daily-install-'+name+('-'+attempt if attempt!='r1' else ''));local.mkdir()
        shell='''set -euo pipefail
unset LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
mkdir /tmp/daily-installed-check
cp -a /candidate/source /candidate/source-manifest.json /tmp/daily-installed-check/
cd /tmp
set +e
timeout 600 python -P /tmp/daily-installed-check/source/experiments/v11_20261206/installed_check.py /tmp/daily-installed-check > /output/check.log 2>&1
result=$?
cp /tmp/daily-installed-check/no-device.json /output/check.json
exit "$result"
'''.replace('PROFILE',name)
        if attempt == 'r2':
            shell=shell.replace('cd /tmp\n', '''mkdir /tmp/daily-fixtures
python -c 'import tarfile; tarfile.open("/checker/test-fixtures.tar.gz").extractall("/tmp/daily-fixtures",filter="data")'
cp -a /tmp/daily-fixtures/source/. /tmp/daily-installed-check/source/
mkdir -p /tmp/.codex-tmp/v11-stack026-actual/vllm_ascend/worker
cp /tmp/daily-fixtures/external026/model_runner_v1.py /tmp/.codex-tmp/v11-stack026-actual/vllm_ascend/worker/model_runner_v1.py
cd /tmp
''').replace('python -P /tmp/daily-installed-check/source/experiments/v11_20261206/installed_check.py',
            'python -P /checker/run_installed.py')
        elif attempt in ('r3','r4'):
            shell=shell.replace('python -P /tmp/daily-installed-check/source/experiments/v11_20261206/installed_check.py',
                                'python -P /checker/daily_image_checks.py')
        (local/'run.sh').write_text(shell,encoding='utf-8',newline='\n')
        remote('import pathlib,shutil; assert shutil.disk_usage("/home").free>=10*1024**3; pathlib.Path('+repr(target)+').mkdir(exist_ok=False)')
        subprocess.run(['scp',str(local/'run.sh'),'npu-dual:'+target+'/run.sh'],check=True,capture_output=True)
        container='dcat-'+revision+'-daily-install-'+name+'-'+attempt
        cmd=['docker','run','--name',container,'--label','owner=demoncat','--network','none','--cpus','2','--memory','6g','--entrypoint','bash',
             '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
             '-v',BASE+':/base:ro','-v',base+'/candidate:/candidate:ro','-v',base+':/checker:ro','-v',target+':/output']
        if name=='026':
            for mount in extra:cmd+=['-v',mount]
        cmd += [image,'/output/run.sh']
        code='import pathlib,subprocess,json,time,hashlib; p=pathlib.Path('+repr(target)+'); cmd='+repr(cmd)+'; container='+repr(container)+'\n'
        code+='''(p/'launch.json').write_text(json.dumps(dict(command=cmd,devices=[],models=[],network='none'),indent=2))
start=time.monotonic()
with (p/'run.log').open('wb') as log:
 try:
  run=subprocess.run(cmd,stdout=log,stderr=log,timeout=720)
  status=dict(exit_code=run.returncode,seconds=time.monotonic()-start)
 except subprocess.TimeoutExpired:
  subprocess.run(['docker','stop','-t','20',container],stdout=log,stderr=log)
  status=dict(exit_code=124,seconds=time.monotonic()-start)
(p/'exit.json').write_text(json.dumps(status,indent=2))
(p/'SHA256SUMS.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS.json'},indent=2))
print(json.dumps(status))
'''
        result=json.loads(remote(code))
        subprocess.run(['scp','npu-dual:'+target+'/*',str(local)],check=True,capture_output=True)
        manifest=json.loads((local/'SHA256SUMS.json').read_bytes())
        for n,h in manifest.items():assert sha(local/n)==h,n
        print(json.dumps(dict(image=name,**result)),flush=True)
        return dict(image=name,**result,originals_sha256=sha(local/'SHA256SUMS.json'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(check,n,i) for n,i in [('qwen4',IMAGE),('026',old_image)]]
        results=[f.result() for f in futures]
    (candidate/('daily-install-'+attempt+'.json')).write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main(*sys.argv[1:])
