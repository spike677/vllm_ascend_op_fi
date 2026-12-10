"""Prepare, optionally start, the authorized Qwen4 readonly observation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]
BASE='/home/dcat-q38-full-20261201/p3-three-channel-readonly-r1-20261210'


def main():
    global BASE
    parser=argparse.ArgumentParser();parser.add_argument('--start',action='store_true')
    parser.add_argument('--revision',choices=['r1','r2'],default='r1')
    parser.add_argument('--number',choices=['w02','w03','w04'],default='w02');args=parser.parse_args()
    BASE='/home/dcat-q38-full-20261201/p3-three-channel-readonly-'+args.revision+'-20261210'
    kit=ROOT/('.codex-tmp/three-channel-kit-'+args.revision)
    receipt=json.loads((kit/'prepare.json').read_bytes())
    assert receipt['result']['exit_code']==0 and not receipt['result']['devices'] and not receipt['result']['running']
    check=json.loads((kit/'output/check.json').read_bytes());assert check['status']=='PASSED'
    files={'three_channel_readonly_window.py':ROOT/'tools/three_channel_readonly_window.py',
           'run_window_base.py':ROOT/'experiments/v2_readonly_20261209/run_window.py'}
    for name in ('worker_probe.py','engine_probe.py','serve_v2.py'):
        files['probe/'+name]=ROOT/'experiments/v2_readonly_20261209'/name
    hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
    for p in files.values():compile(p.read_bytes(),str(p),'exec')
    remote('from pathlib import Path; p=Path('+repr(BASE)+');p.mkdir(exist_ok=True);(p/"probe").mkdir(exist_ok=True)')
    # Existing byte identities may only be reused, never overwritten silently.
    for name,path in files.items():
        remote('from pathlib import Path;import hashlib;p=Path('+repr(BASE+'/'+name)+');'
               'assert not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()=='+repr(hashes[name]))
        subprocess.run(['scp',str(path),'npu-dual:'+BASE+'/'+name],check=True,capture_output=True)
    code='from pathlib import Path;import json,hashlib,shutil,tarfile,subprocess\np=Path('+repr(BASE)+')\n'
    code+='expected='+repr(hashes)+'\nkit_root=Path('+repr(receipt['remote'])+')\n'
    code+='assert hashlib.sha256((kit_root/"kit.tar.gz").read_bytes()).hexdigest()=='+repr(receipt['archive_sha256'])+'\n'
    code+='''for n,h in expected.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
source=kit_root/'kit';target=p/'kit-a6'
manifest=json.loads((source/'manifest.json').read_bytes())
target.mkdir(exist_ok=True)
for n in [*manifest,'manifest.json']:
 src=source/n;dst=target/n;dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert dst.read_bytes()==src.read_bytes(),n
 else:shutil.copyfile(src,dst)
 expected['kit-a6/'+n]=hashlib.sha256(dst.read_bytes()).hexdigest()
old=Path('/home/dcat-q38-full-20261201/v2-readonly-20261209')
requests=(old/'requests16.json').read_bytes()
assert requests==(old/'qwen4-w01/requests16.json').read_bytes(),'READONLY_REQUEST_REFERENCE_CHANGED'
(p/'requests16.json').write_bytes(requests)
expected['requests16.json']=hashlib.sha256(requests).hexdigest()
identity=p/'upload-sha256.json'
if identity.exists():assert json.loads(identity.read_bytes())==expected
else:identity.write_text(json.dumps(expected,indent=2))
result=dict(prepared=True,started=False,manifest_sha256=hashlib.sha256(identity.read_bytes()).hexdigest(),
 source_files=len(expected),home_free_bytes=shutil.disk_usage('/home').free,read_only=True)
'''
    if args.start:
        code+='number='+repr(args.number)+'\n'
        code+='''assert result['home_free_bytes']>=10*1024**3
prior=json.loads(Path('/home/dcat-q38-full-20261201/daily-20261209/w03/state.json').read_bytes())
assert prior['window_closed'] and prior['isolation_removed'],'P2_WINDOW_STILL_ACTIVE'
assert not (p/('qwen4-'+number)).exists(),'WINDOW_ALREADY_EXISTS'
name='dcat-v2-readonly-qwen4-'+number
exists=subprocess.run(['docker','container','inspect',name],capture_output=True)
assert exists.returncode!=0,'CONTAINER_NAME_ALREADY_EXISTS'
with (p/(number+'-controller.log')).open('x') as log:
 child=subprocess.Popen(['python3',str(p/'three_channel_readonly_window.py'),number],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(started=True,controller_pid=child.pid,window='qwen4-'+number)
'''
    code+='print(json.dumps(result))'
    result=json.loads(remote(code))
    folder=ROOT/('.codex-tmp/three-channel-readonly-'+args.revision);folder.mkdir(exist_ok=True)
    (folder/('launch.json' if args.start else 'prepare.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
