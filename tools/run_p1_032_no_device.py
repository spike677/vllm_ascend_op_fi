"""Audit unchanged ca63/ca64 and kit-a5 in the pinned official 0.32 image."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

BASE=Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207')
ROOT=BASE/'p1-032-check'
IMAGE='sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1'

def main():
    assert shutil.disk_usage('/home').free >= 10*1024**3
    kit_archive=ROOT/'readonly-kit-a5.tar.gz'
    assert hashlib.sha256(kit_archive.read_bytes()).hexdigest()=='bffb8ccfeff7b18e76ea6533ec5f67239f01aacad71d782e5dd2ab85c8f7603d'
    kit=ROOT/'kit';kit.mkdir(exist_ok=False)
    with tarfile.open(kit_archive) as t:
        t.extractall(kit,filter='data')
    image=json.loads(subprocess.check_output(['docker','inspect',IMAGE]))[0]
    assert image['Id']==IMAGE
    (ROOT/'image-inspect.json').write_text(json.dumps(image,indent=2)+'\n')
    for candidate in ('ca63','ca64'):
        assert shutil.disk_usage('/home').free >= 10*1024**3
        out=ROOT/candidate;out.mkdir(exist_ok=False)
        script='''set -euo pipefail
unset PYTHONPATH LD_PRELOAD
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
cd /tmp
python -P /checker/inspect_p1_framework.py /output
set +e
timeout 240 python -P /checker/check_p1_source_guards.py --candidate @CANDIDATE@ --manifest /candidate/source-manifest.json --r1-r2-keys /keys/ca63-r1-r2-source-keys.json --output /output/source-guards.json > /output/source-guards.log 2>&1
source_exit=$?
timeout 120 python -P /checker/check_p1_kit_import.py /kit /output/kit-import.json > /output/kit-import.log 2>&1
kit_exit=$?
printf '{"source_exit":%s,"kit_exit":%s}\n' "$source_exit" "$kit_exit" > /output/exits.json
'''.replace('@CANDIDATE@',candidate)
        (out/'run.sh').write_text(script)
        name='dcat-p1-032-'+candidate+'-no-device'
        command=['docker','run','--name',name,'--network','none','--cpus','2','--memory','4g','--entrypoint','bash',
            '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
            '-v',str(BASE/candidate)+':/candidate:ro',
            '-v','/home/dcat-q38-full-20261201/b2-screenshot-r2-20261205/release/wheels:/base:ro',
            '-v',str(ROOT)+':/checker:ro','-v',str(BASE/'ca63-regression-preflight')+':/keys:ro',
            '-v',str(kit)+':/kit:ro','-v',str(out)+':/output',IMAGE,'/output/run.sh']
        (out/'launch.json').write_text(json.dumps(dict(command=command,devices=[],model_mounted=False),indent=2)+'\n')
        with (out/'run.log').open('w') as log:
            try:
                exit_code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','stop','-t','10',name],timeout=30)
                exit_code=124
        inspection=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
        assert not inspection['HostConfig']['Devices'] and not inspection['HostConfig']['Privileged']
        (out/'container-inspect.json').write_text(json.dumps(inspection,indent=2)+'\n')
        receipt=dict(candidate=candidate,exit_code=exit_code,closed=not inspection['State']['Running'],
            at=datetime.datetime.now(datetime.timezone.utc).isoformat(),image_id=IMAGE,
            product_changed=False,devices=False,model_loaded=False)
        (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        (out/'SHA256SUMS.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},indent=2)+'\n')
        print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    main()
