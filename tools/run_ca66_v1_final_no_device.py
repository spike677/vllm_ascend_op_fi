"""Final V1: installed product and bare readonly kit use separate containers."""
import hashlib
import json
from pathlib import Path
import subprocess
from prepare_ca66_v1_no_device import ROOT, LOCAL, CANDIDATE, BASE, IMAGE, remote, sha

REMOTE = '/home/dcat-q38-full-20261201/v1-ca66-kit-a6-20261209/r2'


def main():
    receipt = json.loads((CANDIDATE/'prepare.json').read_bytes())
    files = {'input.tar.gz': CANDIDATE/'input.tar.gz', 'kit-a6.tar.gz': LOCAL/'kit-a6.tar.gz',
             'check_host_entry.py': ROOT/'tools/check_ca65_host_entry.py',
             'check_kit_entry.py': ROOT/'tools/check_ca66_kit_entry.py',
             'server-argv.json': LOCAL/'server-argv.json'}
    hashes = {n: sha(p) for n, p in files.items()}
    print(remote('import pathlib,shutil; assert shutil.disk_usage("/home").free >= 10*1024**3; pathlib.Path('+repr(REMOTE)+').mkdir(exist_ok=False); print("R2_READY")'), flush=True)
    for name, path in files.items():
        subprocess.run(['scp', str(path), 'npu-dual:'+REMOTE+'/'+name], check=True, capture_output=True)
    print(remote('import pathlib,hashlib,tarfile,json; p=pathlib.Path('+repr(REMOTE)+'); expected='+repr(hashes)+'\n'
                 'for n,h in expected.items(): assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
                 '(p/"upload-sha256.json").write_text(json.dumps(expected,indent=2)); (p/"candidate").mkdir(); '
                 'tarfile.open(p/"input.tar.gz").extractall(p/"candidate",filter="data"); '
                 'tarfile.open(p/"kit-a6.tar.gz").extractall(p,filter="data"); print("R2_UPLOAD_SHA_VERIFIED")'), flush=True)
    common = '''set -euo pipefail
unset LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
cd /tmp
'''
    install = '''python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
'''
    full = '''mkdir /tmp/ca66-tests
cp -a /candidate/source /candidate/source-manifest.json /tmp/ca66-tests/
set +e
timeout 600 python -P /tmp/ca66-tests/source/experiments/v11_20261206/installed_check.py /tmp/ca66-tests > /output/tests.log 2>&1
test_exit=$?
cp /tmp/ca66-tests/no-device.json /output/no-device.json
set -e
test "$test_exit" = 0
'''
    host = 'timeout 180 python -P /checker/check_host_entry.py /checker/server-argv.json /output/host-entry.json > /output/host-entry.log 2>&1\n'
    kit = '''timeout 180 python /kit/check.py > /output/kit-import.log 2>&1
timeout 180 python -P /checker/check_kit_entry.py /kit /checker/server-argv.json /output/kit-entry.json > /output/kit-entry.log 2>&1
'''
    checks = [('qwen4-product', IMAGE, common+install+full+host, True),
              ('qwen4-kit-bare', IMAGE, common+kit, False)]
    for version in ('026', '030'):
        original = json.loads((CANDIDATE.parent/'ca65'/('no-device-'+version)/'launch.json').read_bytes())['command']
        image = original[-2]
        checks.append((version+'-host', image, common+install+host, True))
    results = []
    for name, image, shell, product in checks:
        output = LOCAL/('final-'+name); output.mkdir()
        (output/'run.sh').write_text(shell, encoding='utf-8', newline='\n')
        target = REMOTE+'/'+name; container = 'dcat-ca66-v1-r2-'+name
        remote('import pathlib,shutil; assert shutil.disk_usage("/home").free >= 10*1024**3; pathlib.Path('+repr(target)+').mkdir()')
        subprocess.run(['scp', str(output/'run.sh'), 'npu-dual:'+target+'/run.sh'], check=True, capture_output=True)
        command = ['docker', 'run', '--name', container, '--network', 'none', '--cpus', '2', '--memory', '6g', '--entrypoint', 'bash',
                   '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro', '-v', REMOTE+':/checker:ro',
                   '-v', REMOTE+'/kit-a6:/kit:ro', '-v', target+':/output']
        if product:
            command += ['-v', BASE+':/base:ro', '-v', REMOTE+'/candidate:/candidate:ro']
        if name == '026-host':
            original = json.loads((CANDIDATE.parent/'ca65/no-device-026/launch.json').read_bytes())['command']
            binds = [original[i+1] for i, arg in enumerate(original[:-1]) if arg == '-v']
            # Same-image CANN overlay already verified for 0.26; keep original bytes.
            for bind in binds:
                if '/usr/local/Ascend/' in bind.split(':')[1] and '/driver' not in bind.split(':')[1]:
                    command += ['-v', bind]
        command += [image, '/output/run.sh']
        code = 'import pathlib,subprocess,json,time,hashlib; p=pathlib.Path('+repr(target)+'); command='+repr(command)+'; container='+repr(container)+'\n'
        code += '''(p/'launch.json').write_text(json.dumps(dict(command=command,devices=[],models=[],network='none'),indent=2))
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
        print(name+': '+remote(code), flush=True)
        subprocess.run(['scp', '-r', 'npu-dual:'+target+'/.', str(output)], check=True, capture_output=True)
        for filename, digest in json.loads((output/'SHA256SUMS.json').read_bytes()).items():
            assert sha(output/filename) == digest, filename
        status = json.loads((output/'result.json').read_bytes())
        results.append(dict(name=name, **status, raw_manifest_sha256=sha(output/'SHA256SUMS.json')))
        (LOCAL/'final-results.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(dict(candidate=receipt, checks=results)), flush=True)


if __name__ == '__main__':
    main()
