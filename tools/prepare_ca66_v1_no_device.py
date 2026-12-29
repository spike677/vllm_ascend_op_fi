"""Authorized ca66/kit-a6 transfer and bounded, no-device Qwen4 validation."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT/'.codex-tmp/v1-a6'
CANDIDATE = ROOT/'.codex-tmp/contracts-candidates/ca66'
REMOTE = '/home/dcat-q38-full-20261201/v1-ca66-kit-a6-20261209'
IMAGE = 'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
BASE = '/home/dcat-q38-full-20261201/b2-screenshot-r2-20261205/release/wheels'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(code):
    compile(code, '<remote>', 'exec')
    r = subprocess.run(['ssh', 'npu-dual', 'python3 -'], input=code.encode(), capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors='replace') + r.stdout.decode(errors='replace'))
    return r.stdout.decode()


def main():
    assert json.loads((CANDIDATE/'cpu.json').read_bytes())['status'] == 'PASSED'
    files = {'input.tar.gz': CANDIDATE/'input.tar.gz', 'kit-a6.tar.gz': LOCAL/'kit-a6.tar.gz',
             'check_host_entry.py': ROOT/'tools/check_ca65_host_entry.py',
             'check_kit_entry.py': ROOT/'tools/check_ca66_kit_entry.py',
             'check_kit_import.py': ROOT/'tools/check_p1_kit_import.py'}
    argv = json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-030/server-argv.json').read_bytes())
    argv[argv.index('--limit-mm-per-prompt') + 1] = '{"image":0,"video":0}'
    (LOCAL/'server-argv.json').write_text(json.dumps(argv, indent=2)+'\n')
    files['server-argv.json'] = LOCAL/'server-argv.json'
    shell = '''set -euo pipefail
unset LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
mkdir /tmp/ca66-tests
cp -a /candidate/source /candidate/source-manifest.json /tmp/ca66-tests/
cd /tmp
set +e
timeout 600 python -P /tmp/ca66-tests/source/experiments/v11_20261206/installed_check.py /tmp/ca66-tests > /output/tests.log 2>&1
tests_exit=$?
cp /tmp/ca66-tests/no-device.json /output/no-device.json
timeout 180 python -P /checker/check_host_entry.py /checker/server-argv.json /output/host-entry.json > /output/host-entry.log 2>&1
host_exit=$?
timeout 180 python /kit/check.py > /output/kit-import.log 2>&1
kit_import_exit=$?
timeout 180 python -P /checker/check_kit_entry.py /kit /checker/server-argv.json /output/kit-entry.json > /output/kit-entry.log 2>&1
kit_entry_exit=$?
printf '{"tests_exit":%s,"host_exit":%s,"kit_import_exit":%s,"kit_entry_exit":%s}\n' "$tests_exit" "$host_exit" "$kit_import_exit" "$kit_entry_exit" > /output/exits.json
test "$tests_exit" = 0 && test "$host_exit" = 0 && test "$kit_import_exit" = 0 && test "$kit_entry_exit" = 0
'''
    (LOCAL/'run.sh').write_text(shell, encoding='utf-8', newline='\n')
    files['run.sh'] = LOCAL/'run.sh'
    hashes = {name: sha(path) for name, path in files.items()}
    print(remote('import pathlib,shutil; p=pathlib.Path('+repr(REMOTE)+'); assert shutil.disk_usage("/home").free >= 10*1024**3; p.mkdir(exist_ok=False); print("DIRECTORY_READY")'), flush=True)
    for name, path in files.items():
        subprocess.run(['scp', str(path), 'npu-dual:'+REMOTE+'/'+name], check=True, capture_output=True)
    print(remote('import pathlib,hashlib,tarfile,json; p=pathlib.Path('+repr(REMOTE)+'); expected='+repr(hashes)+'\n'
                 'for n,h in expected.items(): assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
                 '(p/"upload-sha256.json").write_text(json.dumps(expected,indent=2)); (p/"candidate").mkdir(); '
                 'tarfile.open(p/"input.tar.gz").extractall(p/"candidate",filter="data"); '
                 'tarfile.open(p/"kit-a6.tar.gz").extractall(p,filter="data"); (p/"qwen4-w01").mkdir(); print("ALL_UPLOAD_SHA_VERIFIED")'), flush=True)
    command = ['docker', 'run', '--name', 'dcat-ca66-v1-qwen4-nodevice-w01', '--network', 'none',
               '--cpus', '2', '--memory', '6g', '--entrypoint', 'bash',
               '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
               '-v', BASE+':/base:ro', '-v', REMOTE+'/candidate:/candidate:ro',
               '-v', REMOTE+':/checker:ro', '-v', REMOTE+'/kit-a6:/kit:ro',
               '-v', REMOTE+'/qwen4-w01:/output', IMAGE, '/checker/run.sh']
    (LOCAL/'launch.json').write_text(json.dumps(dict(command=command, devices=[], models=[], network='none'), indent=2)+'\n')
    code = 'import pathlib,subprocess,json,time; p=pathlib.Path('+repr(REMOTE+'/qwen4-w01')+'); command='+repr(command)+'\n'
    code += '''(p/'launch.json').write_text(json.dumps(dict(command=command,devices=[],models=[],network='none'),indent=2))
start=time.monotonic()
with (p/'run.log').open('wb') as log:
    try:
        completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        status=dict(exit_code=completed.returncode,seconds=time.monotonic()-start)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','20','dcat-ca66-v1-qwen4-nodevice-w01'],check=False,stdout=log,stderr=log)
        status=dict(exit_code=124,seconds=time.monotonic()-start,error='BOUNDED_NO_DEVICE_TIMEOUT')
(p/'result.json').write_text(json.dumps(status,indent=2))
inspection=json.loads(subprocess.check_output(['docker','inspect','dcat-ca66-v1-qwen4-nodevice-w01']))[0]
(p/'isolation.json').write_text(json.dumps(dict(devices=inspection['HostConfig']['Devices'],network=inspection['HostConfig']['NetworkMode'],mounts=[dict(destination=x['Destination'],rw=x['RW']) for x in inspection['Mounts']],running=inspection['State']['Running']),indent=2))
import hashlib
(p/'SHA256SUMS.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS.json'},indent=2))
print(json.dumps(status))
'''
    print(remote(code), flush=True)
    output = LOCAL/'qwen4-w01'; output.mkdir()
    subprocess.run(['scp', '-r', 'npu-dual:'+REMOTE+'/qwen4-w01/.', str(output)], check=True, capture_output=True)
    for name, digest in json.loads((output/'SHA256SUMS.json').read_bytes()).items():
        assert sha(output/name) == digest, name
    print(json.dumps(json.loads((output/'exits.json').read_bytes())), flush=True)


if __name__ == '__main__':
    main()
