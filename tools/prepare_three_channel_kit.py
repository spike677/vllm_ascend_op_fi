"""Upload the authorized read-only kit and check it without devices/models."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from prepare_ca66_v1_no_device import remote

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kit', type=Path)
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    assert args.revision.startswith('r') and args.revision[1:].isdigit()
    kit = args.kit.resolve()
    manifest = json.loads((kit / 'manifest.json').read_bytes())
    for name, expected in manifest.items():
        assert (kit / name).resolve().is_relative_to(kit)
        assert sha(kit / name) == expected, name
    folder = ROOT / '.codex-tmp' / ('three-channel-kit-' + args.revision)
    folder.mkdir(exist_ok=False)
    archive = folder / 'kit.tar.gz'
    with tarfile.open(archive, 'w:gz') as out:
        for name in sorted([*manifest, 'manifest.json']):
            out.add(kit / name, arcname='kit/' + name, recursive=False)
    base = '/home/dcat-q38-full-20261201/three-channel-kit-' + args.revision + '-20261210'
    remote('import pathlib,shutil; assert shutil.disk_usage("/home").free>=10*1024**3; '
           'pathlib.Path(' + repr(base) + ').mkdir(exist_ok=False)')
    files = {'kit.tar.gz': archive, 'check_three_channel_kit.py': ROOT / 'tools/check_three_channel_kit.py'}
    hashes = {name: sha(path) for name, path in files.items()}
    for name, path in files.items():
        subprocess.run(['scp', str(path), 'npu-dual:' + base + '/' + name], check=True, capture_output=True)
    name = 'dcat-three-channel-kit-' + args.revision + '-nodevice'
    command = ['docker', 'run', '--runtime', 'runc', '--name', name, '--network', 'none',
        '--cpus', '2', '--memory', '6g', '--entrypoint', 'bash',
        '-v', base + '/kit:/kit:ro', '-v', base + ':/checker:ro', '-v', base + '/output:/output',
        '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro', IMAGE, '-c',
        'set -euo pipefail; unset LD_PRELOAD; export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1; '
        'export PYTHONPATH=/kit:${PYTHONPATH:-}; '
        'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}; '
        'python -P /kit/check.py; python -P /checker/check_three_channel_kit.py']
    code = 'import pathlib,hashlib,json,tarfile,subprocess,time\np=pathlib.Path(' + repr(base) + ')\n'
    code += 'expected=' + repr(hashes) + '\ncommand=' + repr(command) + '\nname=' + repr(name) + '\n'
    code += '''for n,h in expected.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
(p/'upload-sha256.json').write_text(json.dumps(expected,indent=2))
with tarfile.open(p/'kit.tar.gz') as t:t.extractall(p,filter='data')
out=p/'output';out.mkdir()
(out/'launch.json').write_text(json.dumps(dict(command=command,devices=[],models=[],network='none'),indent=2))
start=time.monotonic()
with (out/'check.log').open('wb') as log:
 try:
  r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240)
  result=dict(exit_code=r.returncode,seconds=time.monotonic()-start)
 except subprocess.TimeoutExpired:
  subprocess.run(['docker','stop','-t','20',name],stdout=log,stderr=log,timeout=40)
  result=dict(exit_code=124,reason='NO_DEVICE_CHECK_TIMEOUT',seconds=time.monotonic()-start)
info=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
result.update(devices=info['HostConfig']['Devices'],running=info['State']['Running'])
assert not result['devices'] and not result['running']
(out/'result.json').write_text(json.dumps(result,indent=2))
(out/'SHA256SUMS.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()},indent=2))
print(json.dumps(result))
'''
    result = json.loads(remote(code))
    output = folder / 'output'
    output.mkdir()
    subprocess.run(['scp', '-r', 'npu-dual:' + base + '/output/.', str(output)], check=True, capture_output=True)
    for n, h in json.loads((output / 'SHA256SUMS.json').read_bytes()).items():
        assert sha(output / n) == h, n
    (folder / 'prepare.json').write_text(json.dumps(dict(remote=base, archive_sha256=sha(archive),
        kit_manifest_sha256=sha(kit / 'manifest.json'), result=result), indent=2) + '\n')
    print(json.dumps(result))
    assert result['exit_code'] == 0, 'READONLY_KIT_CHECK_FAILED'


if __name__ == '__main__':
    main()
