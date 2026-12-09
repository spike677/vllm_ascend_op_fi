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
    source=ROOT/'tools/v3_window.py';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    compile(source.read_bytes(),str(source),'exec')
    remote('import pathlib,hashlib; p=pathlib.Path('+repr(BASE+'/controller-r1')+'); p.mkdir(parents=True,exist_ok=True); f=p/"v3_window.py"; assert not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()=='+repr(digest))
    subprocess.run(['scp',str(source),'npu-dual:'+BASE+'/controller-r1/v3_window.py'],check=True,capture_output=True)
    code='import pathlib,hashlib,json,subprocess,shutil; base=pathlib.Path('+repr(BASE)+'); expected='+repr(digest)+'\n'
    code+='''p=base/'controller-r1/v3_window.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
compile(p.read_bytes(),str(p),'exec')
assert shutil.disk_usage('/home').free>=10*1024**3
candidate=pathlib.Path('/home/dcat-q38-full-20261201/b-cpu-r2-20261209/candidate')
assert hashlib.sha256((candidate/'source-manifest.json').read_bytes()).hexdigest()=='9150091d4d64299fe387709d03c5eca45e9d3ca64a9411223c5d820115459121'
old=pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/ca63-regression-r1-w01/catalogue-after-binding.json')
assert old.is_file(),str(old)
result=dict(controller_sha256=expected,source_manifest_sha256='9150091d4d64299fe387709d03c5eca45e9d3ca64a9411223c5d820115459121',home_free_bytes=shutil.disk_usage('/home').free,prepared=True)
'''
    if args.start:
        code+='''assert not (base/'w01').exists()
with (base/'controller-r1/w01-controller.log').open('x') as log:
    child=subprocess.Popen(['python3',str(p),'w01'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(controller_pid=child.pid,window='w01',started=True)
'''
    code+='''(base/'controller-r1/launch-receipt.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''
    result=json.loads(remote(code))
    local=ROOT/'.codex-tmp/v3-20261209';local.mkdir(exist_ok=True)
    (local/'launch-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
