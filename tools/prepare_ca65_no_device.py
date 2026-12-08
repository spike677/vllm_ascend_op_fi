"""Upload authorized ca65 and check both images with no network/model/device."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent/'blue-v11-ca64-20261208/.codex-tmp/contracts-candidates/ca65'
LOCAL = ROOT/'.codex-tmp/contracts-candidates/ca65'
REMOTE = '/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207'


def call(args, **kwargs):
    return subprocess.check_output(args, **kwargs).decode('utf-8')


def remote(code):
    return call(['ssh', 'npu-dual', 'python3 -c '+shlex.quote(code)])


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    for filename in ('prepare.json', 'cpu.json', 'source-manifest.json', 'input.tar.gz', 'dcatpfi_b3_candidate-0.0.0.dev1-py3-none-any.whl'):
        shutil.copyfile(SOURCE/filename, LOCAL/filename)
    with tarfile.open(LOCAL/'input.tar.gz') as archive:
        archive.extractall(LOCAL/'extracted', filter='data')
    manifest = json.loads((LOCAL/'source-manifest.json').read_bytes())
    for name, sha in manifest.items():
        assert hashlib.sha256((LOCAL/'extracted/source'/name).read_bytes()).hexdigest() == sha
    prepare = json.loads((LOCAL/'prepare.json').read_bytes())
    print(remote('from pathlib import Path; p=Path('+repr(REMOTE+'/ca65')+'); p.mkdir(exist_ok=False)'), flush=True)
    call(['scp', str(LOCAL/'input.tar.gz'), 'npu-dual:'+REMOTE+'/ca65/input.tar.gz'])
    print(remote('import pathlib,hashlib,tarfile; p=pathlib.Path('+repr(REMOTE+'/ca65')+'); assert hashlib.sha256((p/"input.tar.gz").read_bytes()).hexdigest()=='+repr(prepare['archive_sha256'])+'; tarfile.open(p/"input.tar.gz").extractall(p,filter="data"); print("CA65_UPLOAD_SHA_VERIFIED")'), flush=True)
    for version in ('026', '030'):
        output = LOCAL/('no-device-'+version); output.mkdir(exist_ok=False)
        shutil.copyfile(ROOT/'tools/check_ca65_host_entry.py', output/'check_host_entry.py')
        shutil.copyfile(ROOT/'.codex-tmp/ca64-030-launch-preflight-native-parser/server-argv.json', output/'server-argv.json')
        # Tests write receipts to their root; preserve candidate source bytes in a private copy.
        shell = '''set -euo pipefail
unset PYTHONPATH LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
mkdir /tmp/ca65-tests
cp -a /candidate/source /candidate/source-manifest.json /tmp/ca65-tests/
cd /tmp
set +e
python -P /tmp/ca65-tests/source/experiments/v11_20261206/installed_check.py /tmp/ca65-tests > /output/tests.log 2>&1
tests_exit=$?
cp /tmp/ca65-tests/no-device.json /output/no-device.json
python -P /output/check_host_entry.py /output/server-argv.json /output/host-entry.json > /output/host-entry.log 2>&1
host_exit=$?
printf '{"tests_exit":%s,"host_exit":%s}\n' "$tests_exit" "$host_exit" > /output/exits.json
test "$tests_exit" = 0 && test "$host_exit" = 0
'''
        if version == '026':
            shell = shell.replace('unset PYTHONPATH LD_PRELOAD', 'source /usr/local/Ascend/cann/set_env.sh\nunset PYTHONPATH LD_PRELOAD')
        (output/'run.sh').write_text(shell, encoding='utf-8', newline='\n')
        target = REMOTE+'/ca65-no-device-'+version
        remote('from pathlib import Path; Path('+repr(target)+').mkdir(exist_ok=False)')
        for filename in ('run.sh', 'check_host_entry.py', 'server-argv.json'):
            call(['scp', str(output/filename), 'npu-dual:'+target+'/'+filename])
        if version == '030':
            command = json.loads((ROOT/'.codex-tmp/ca64-030-launch-preflight-native-parser/launch.json').read_bytes())['command']
            command = [s.replace('dcat-ca64-030-native-parser-only', 'dcat-ca65-no-device-030')
                       .replace(REMOTE+'/ca64-030-launch-preflight-native-parser', target)
                       .replace(REMOTE+'/ca64:', REMOTE+'/ca65:') for s in command]
        else:
            old = json.loads((ROOT.parent/'blue-v11-ca64-20261208/.codex-tmp/contracts-candidates/ca64/no-device-container.json').read_bytes())
            command = ['docker', 'run', '--name', 'dcat-ca65-no-device-026', '--network', 'none', '--cpus', '2', '--memory', '4g', '--entrypoint', 'bash']
            for bind in old['HostConfig']['Binds']:
                bind = bind.replace(REMOTE+'/ca64:/candidate:rw', REMOTE+'/ca65:/candidate:ro').replace('/release:/baseline:ro','/release/wheels:/base:ro')
                command += ['-v', bind]
            command += ['-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro', '-v', target+':/output', old['Image'], '/output/run.sh']
        (output/'launch.json').write_text(json.dumps(dict(command=command, devices=[], model_mounted=False, network='none'), indent=2)+'\n')
        code = 'import subprocess,json,pathlib; p=pathlib.Path('+repr(target)+'); command='+repr(command)+'; log=(p/"run.log").open("wb"); r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600); log.close(); p.joinpath("docker-exit.json").write_text(json.dumps({"exit_code":r.returncode})); print(json.dumps({"version":'+repr(version)+',"exit_code":r.returncode})); p.joinpath("container-inspect.json").write_bytes(subprocess.check_output(["docker","inspect",'+repr('dcat-ca65-no-device-'+version)+']))'
        print(remote(code), flush=True)
        call(['scp', '-r', 'npu-dual:'+target+'/.', str(output)])
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
        (output/'SHA256SUMS.json').write_text(json.dumps(hashes, indent=2)+'\n')
        print(json.dumps(dict(version=version, exits=json.loads((output/'exits.json').read_bytes()))), flush=True)


if __name__ == '__main__':
    main()
