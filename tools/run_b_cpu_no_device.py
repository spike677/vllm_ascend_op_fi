"""Upload this approved B CPU revision and check two images without devices."""
import json
from pathlib import Path
import subprocess
import sys
from prepare_ca66_v1_no_device import ROOT, BASE, IMAGE, remote, sha


def main(revision):
    candidate = ROOT/'.codex-tmp/contracts-candidates'/revision
    base = '/home/dcat-q38-full-20261201/'+revision
    assert json.loads((candidate/'cpu.json').read_bytes())['status'] == 'PASSED'
    files = {'input.tar.gz': candidate/'input.tar.gz', 'check.py': ROOT/'tools/check_b_runner_installed.py'}
    hashes = {n:sha(p) for n,p in files.items()}
    remote('import pathlib,shutil; assert shutil.disk_usage("/home").free >= 10*1024**3; pathlib.Path('+repr(base)+').mkdir(exist_ok=False)')
    for n,p in files.items():
        subprocess.run(['scp', str(p), 'npu-dual:'+base+'/'+n], check=True, capture_output=True)
    remote('import pathlib,hashlib,json,tarfile; p=pathlib.Path('+repr(base)+'); expected='+repr(hashes)+'\n'
           'for n,h in expected.items(): assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
           '(p/"upload-sha.json").write_text(json.dumps(expected,indent=2)); (p/"candidate").mkdir(); tarfile.open(p/"input.tar.gz").extractall(p/"candidate",filter="data")')
    old = json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-026/launch.json').read_bytes())['command']
    old_image = next(x for x in old if x.startswith('sha256:'))
    extra = [old[i+1] for i,arg in enumerate(old[:-1]) if arg=='-v' and '/usr/local/Ascend/' in old[i+1].split(':')[1] and '/driver' not in old[i+1].split(':')[1]]
    results=[]
    for name, image, protocol in [('qwen4',IMAGE,'prepared_batch'), ('026',old_image,'stored_batch')]:
        local=candidate/('no-device-'+name); local.mkdir(exist_ok=False)
        target=base+'/'+name; container='dcat-'+revision+'-'+name
        shell='''set -euo pipefail
unset LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
cd /tmp
timeout 600 python -P /checker/check.py /candidate '''+protocol+' /output/check.json > /output/check.log 2>&1\n'
        (local/'run.sh').write_text(shell,encoding='utf-8',newline='\n')
        remote('import pathlib,shutil; assert shutil.disk_usage("/home").free >= 10*1024**3; pathlib.Path('+repr(target)+').mkdir(exist_ok=False)')
        subprocess.run(['scp',str(local/'run.sh'),'npu-dual:'+target+'/run.sh'],check=True,capture_output=True)
        command=['docker','run','--name',container,'--network','none','--cpus','2','--memory','6g','--entrypoint','bash',
                 '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
                 '-v',BASE+':/base:ro','-v',base+'/candidate:/candidate:ro','-v',base+':/checker:ro','-v',target+':/output']
        if name=='026':
            for mount in extra:command+=['-v',mount]
        command += [image,'/output/run.sh']
        code='import pathlib,subprocess,json,time,hashlib; p=pathlib.Path('+repr(target)+'); command='+repr(command)+'; container='+repr(container)+'\n'
        code+='''(p/'launch.json').write_text(json.dumps(dict(command=command,devices=[],models=[],network='none'),indent=2))
start=time.monotonic()
with (p/'run.log').open('wb') as log:
    try:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        status=dict(exit_code=result.returncode,seconds=time.monotonic()-start)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','20',container],stdout=log,stderr=log)
        status=dict(exit_code=124,seconds=time.monotonic()-start,error='BOUNDED_NO_DEVICE_TIMEOUT')
(p/'result.json').write_text(json.dumps(status,indent=2))
i=json.loads(subprocess.check_output(['docker','inspect',container]))[0]
(p/'isolation.json').write_text(json.dumps(dict(devices=i['HostConfig']['Devices'],network=i['HostConfig']['NetworkMode'],running=i['State']['Running'],mounts=[dict(destination=m['Destination'],rw=m['RW']) for m in i['Mounts']]),indent=2))
(p/'SHA256SUMS.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS.json'},indent=2))
print(json.dumps(status))
'''
        print(name+': '+remote(code),flush=True)
        subprocess.run(['scp','-r','npu-dual:'+target+'/.',str(local)],check=True,capture_output=True)
        for n,h in json.loads((local/'SHA256SUMS.json').read_bytes()).items():assert sha(local/n)==h,n
        result=json.loads((local/'result.json').read_bytes());results.append(dict(name=name,**result))
        (candidate/'no-device-results.json').write_text(json.dumps(results,indent=2)+'\n')
        if result['exit_code']:
            raise SystemExit('NO_DEVICE_FAILED:'+name)


if __name__=='__main__':main(sys.argv[1])
