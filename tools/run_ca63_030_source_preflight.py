"""Run on 124: exact-image, no-device installed-wheel source audit."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

BASE=Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207')
ROOT=BASE/'ca63-regression-preflight'
IMAGE='sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db'
NAME='dcat-ca63-v030-source-only'


def main():
    assert shutil.disk_usage('/home').free>=10*1024**3
    image=json.loads(subprocess.check_output(['docker','image','inspect','quay.io/ascend/vllm-ascend:v0.30.0']))[0]
    assert image['Id']==IMAGE, ('IMAGE_ID_MISMATCH',image['Id'],IMAGE)
    wheel=BASE/'ca63/dcatpfi_b3_candidate-0.0.0.dev1-py3-none-any.whl'
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()=='c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574'
    output=ROOT/'v030-source-preflight';output.mkdir(exist_ok=False)
    (output/'image-inspect.json').write_text(json.dumps(image,indent=2)+'\n')
    script='''set -euo pipefail
unset PYTHONPATH LD_PRELOAD
export PYTHONPATH= TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
cd /tmp
python /checker/check_ca63_030_sources.py --manifest /candidate/source-manifest.json --r1-r2-keys /checker/ca63-r1-r2-source-keys.json --output /output/source-guards.json
find /usr/local/Ascend -maxdepth 5 -type f \\( -name version.info -o -name version.cfg -o -name '*install.info' \\) -print -exec cat {} \\; > /output/cann-version-files.txt
'''
    (output/'run.sh').write_text(script)
    args=['docker','run','--name',NAME,'--network','none','--cpus','2','--memory','4g',
        '--entrypoint','bash','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0',
        '-v',str(BASE/'ca63')+':/candidate:ro',
        '-v','/home/dcat-q38-full-20261201/b2-screenshot-r2-20261205/release/wheels:/base:ro',
        '-v',str(ROOT)+':/checker:ro','-v',str(output)+':/output',IMAGE,'/output/run.sh']
    launch=dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=args,
        image_id=IMAGE,devices=[],privileged=False,network='none',candidate='ca63',
        audit_tools_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ('check_ca63_030_sources.py','run_ca63_030_source_preflight.py',
                         'ca63-r1-r2-source-keys.json')})
    (output/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
    try:
        with (output/'install-and-check.log').open('w') as log:
            run=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        code=run.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','10',NAME],timeout=30)
        code=124
    inspection=json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
    assert not inspection['HostConfig']['Privileged'] and not inspection['HostConfig']['Devices']
    (output/'container-inspect.json').write_text(json.dumps(inspection,indent=2)+'\n')
    receipt=dict(exit_code=code,closed=not inspection['State']['Running'],
        completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),device_access=False)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (output/'SHA256SUMS.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir()) if p.is_file()},indent=2)+'\n')
    print(json.dumps(receipt));raise SystemExit(code)


if __name__=='__main__':main()
