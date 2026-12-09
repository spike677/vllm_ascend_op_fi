"""Stage a sealed V3 controller; start only with explicit --start."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]
BASE='/home/dcat-q38-full-20261201/v3-20261209'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--start',action='store_true');args=parser.parse_args()
    gate=json.loads((ROOT/'.codex-tmp/contracts-candidates/b-cpu-r4b-20261209/v3-offline-gate.json').read_bytes())
    assert gate['device_launch_gate']=='PASSED' and gate['profiles']['qwen4']['R1_source_signature_clear']==21
    source=ROOT/'tools/v3_window.py';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    compile(source.read_bytes(),str(source),'exec')
    remote('import pathlib,hashlib; p=pathlib.Path('+repr(BASE+'/controller-r2')+'); p.mkdir(parents=True,exist_ok=True); f=p/"v3_window.py"; assert not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()=='+repr(digest))
    subprocess.run(['scp',str(source),'npu-dual:'+BASE+'/controller-r2/v3_window.py'],check=True,capture_output=True)
    code='import pathlib,hashlib,json,subprocess,shutil; base=pathlib.Path('+repr(BASE)+'); expected='+repr(digest)+'\n'
    code+='''p=base/'controller-r2/v3_window.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
compile(p.read_bytes(),str(p),'exec')
assert shutil.disk_usage('/home').free>=10*1024**3
candidate=pathlib.Path('/home/dcat-q38-full-20261201/b-cpu-r4b-20261209/candidate')
assert hashlib.sha256((candidate/'source-manifest.json').read_bytes()).hexdigest()=='25f3c024fdaa0b743aa345bc01ee2859c67b5fbbc1e7aa1c8ce7605afe8b513a'
old=pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/ca63-regression-r1-w01/catalogue-after-binding.json')
assert old.is_file(),str(old)
result=dict(controller_sha256=expected,source_manifest_sha256='25f3c024fdaa0b743aa345bc01ee2859c67b5fbbc1e7aa1c8ce7605afe8b513a',home_free_bytes=shutil.disk_usage('/home').free,prepared=True)
'''
    if args.start:
        code+='''assert not (base/'w02').exists()
with (base/'controller-r2/w02-controller.log').open('x') as log:
    child=subprocess.Popen(['python3',str(p),'w02'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(controller_pid=child.pid,window='w02',started=True)
'''
    code+='''(base/'controller-r2/launch-receipt.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''
    result=json.loads(remote(code))
    local=ROOT/'.codex-tmp/v3-20261209';local.mkdir(exist_ok=True)
    (local/'launch-w02-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
