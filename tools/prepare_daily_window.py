"""Start authorized P2 only after the fixed candidate's image checks pass."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]
BASE='/home/dcat-q38-full-20261201/daily-20261209'
CANDIDATE=ROOT/'.codex-tmp/contracts-candidates/daily-r1-20261209'
MANIFEST='939dec1d9c596ab7d85bcf66f581cb94b0501609a324e53f46219bbef7e4922b'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('window');parser.add_argument('profile',choices=['qwen4','026'])
    parser.add_argument('--start',action='store_true');parser.add_argument('--measure',action='store_true');parser.add_argument('--names',nargs='+');args=parser.parse_args()
    if args.names:
        from review_daily_window import NAMES
        assert len(set(args.names))==len(args.names) and set(args.names)<=set(NAMES)
    assert args.window.startswith('w') and args.window[1:].isdigit()
    assert sha(CANDIDATE/'source-manifest.json')==MANIFEST
    receipts={}
    for profile in ('026','qwen4'):
        path=CANDIDATE/('daily-install-'+profile+'-r3/check.json');r=json.loads(path.read_bytes())
        assert r['status']=='PASSED' and r['tests']==17 and r['skipped']==0 and not r['source_imports'],profile
        assert r['source_manifest_sha256']==MANIFEST
        receipts[profile]=sha(path)
    source=ROOT/'tools/daily_window.py';compile(source.read_bytes(),str(source),'exec');digest=sha(source)
    measurement={p.name:sha(p) for p in sorted((ROOT/'tools/p2_measurement').glob('*.py'))} if args.measure else {}
    if args.measure:assert set(measurement)=={'b3_effect.py','b3_effect_batch.py','b3_effect_policy.py'}
    bundle=hashlib.sha256(json.dumps(dict(controller=digest,measurement=measurement),sort_keys=True).encode()).hexdigest()
    controller=BASE+'/controller-'+bundle[:12]
    remote('import pathlib; pathlib.Path('+repr(controller)+').mkdir(parents=True,exist_ok=True)')
    subprocess.run(['scp',str(source),'npu-dual:'+controller+'/daily_window.py'],check=True,capture_output=True)
    for name in measurement:
        subprocess.run(['scp',str(ROOT/'tools/p2_measurement'/name),'npu-dual:'+controller+'/'+name],check=True,capture_output=True)
    old=json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-026/launch.json').read_bytes())['command']
    overlay=[old[i+1] for i,v in enumerate(old[:-1]) if v=='-v' and '/usr/local/Ascend/' in old[i+1].split(':')[1] and '/driver' not in old[i+1].split(':')[1]]
    code='import pathlib,hashlib,json,subprocess,shutil; base=pathlib.Path('+repr(BASE)+'); controller=pathlib.Path('+repr(controller)+'); receipts='+repr(receipts)+'\n'
    code+='''assert shutil.disk_usage('/home').free>=10*1024**3
for profile,expected in receipts.items():
 p=pathlib.Path('/home/dcat-q38-full-20261201/daily-r1-20261209-daily-install-r3')/profile/'check.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
candidate=pathlib.Path('/home/dcat-q38-full-20261201/daily-r1-20261209/candidate')
'''
    code+='assert hashlib.sha256((candidate/"source-manifest.json").read_bytes()).hexdigest()=='+repr(MANIFEST)+'\n'
    code+='assert hashlib.sha256((controller/"daily_window.py").read_bytes()).hexdigest()=='+repr(digest)+'\n'
    code+='measurement='+repr(measurement)+'\n'
    code+='''for name,expected in measurement.items():assert hashlib.sha256((controller/name).read_bytes()).hexdigest()==expected
(controller/'measurement-manifest.json').write_text(json.dumps(measurement,sort_keys=True,indent=2)+'\\n')
if measurement:
 import sys,importlib.util
 sys.path.insert(0,str(candidate/'source'))
 for filename in ('b3_effect_batch.py','b3_effect_policy.py','b3_effect.py'):
  qualified='dcatpfi_tools.'+('p2_measure' if filename=='b3_effect.py' else pathlib.Path(filename).stem)
  spec=importlib.util.spec_from_file_location(qualified,controller/filename)
  module=importlib.util.module_from_spec(spec);sys.modules[qualified]=module;spec.loader.exec_module(module)
 assert len(module.QUESTIONS)==4
 (controller/'measurement-host-preflight.json').write_text(json.dumps(dict(status='PASSED',files=measurement,gpu_used=False))+'\\n')
'''
    code+='overlay='+repr(overlay)+'\n'
    code+='''p=base/'overlay-026.json'
if p.exists():assert json.loads(p.read_bytes())==overlay
else:p.write_text(json.dumps(overlay,indent=2)+'\\n')
result=dict(prepared=True,home_free_bytes=shutil.disk_usage('/home').free,started=False)
'''
    if args.start:
        code+='window='+repr(args.window)+'; profile='+repr(args.profile)+'; measure='+repr(args.measure)+'; names='+repr(args.names)+'\n'
        code+='''assert not (base/window).exists(),'WINDOW_EXISTS'
with (controller/(window+'-controller.log')).open('x') as log:
 child=subprocess.Popen(['python3',str(controller/'daily_window.py'),window,profile,'measure' if measure else 'plain']+([','.join(names)] if names else []),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(started=True,controller_pid=child.pid,window=window,profile=profile,measure_validation4=measure)
'''
    code+='result.update(controller_sha256='+repr(digest)+',source_manifest_sha256='+repr(MANIFEST)+')\n'
    code+='(controller/'+repr(args.window+'-launch.json')+').write_text(json.dumps(result,indent=2)+"\\n");print(json.dumps(result))'
    result=json.loads(remote(code));local=ROOT/'.codex-tmp/daily-20261209';local.mkdir(exist_ok=True)
    (local/(args.window+'-launch.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
