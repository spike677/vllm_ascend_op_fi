"""Upload/check a readonly control kit, then start only on explicit --start."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from build_p3_observer_control import build,ROOT
from prepare_ca66_v1_no_device import remote
BASE='/home/dcat-q38-full-20261201/p3-observer-control-r2-20261210'
IMAGE='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--start',action='store_true');args=parser.parse_args()
    local=build()
    files={n:local/n for n in ('run_window.py','requests16.json')}
    files['probe/serve_v2.py']=local/'serve_v2.py'
    files['probe/observer_control_probe.py']=ROOT/'experiments/v2_readonly_20261209/observer_control_probe.py'
    files['p3_docker_inventory.py']=ROOT/'tools/p3_docker_inventory.py'
    check='''import json,tempfile,torch
from observer_control_probe import Recorder
class Model:
 def compute_logits(self,x): return x+1
m=Model();original=Model.compute_logits
with tempfile.TemporaryDirectory() as p:
 r=Recorder(m,0,p);r.begin('off');x=torch.tensor([1.,2.]);y=m.compute_logits(x);e=r.end()
 assert e['complete'] and e['class_function_owned'] and len(e['events'])==1
 inner=m.compute_logits;m.compute_logits=lambda x:inner(x)
 r.begin('on');z=m.compute_logits(x);f=r.end();assert torch.equal(y,z) and e['events'][0]['sha256']==f['events'][0]['sha256']
 del m.compute_logits;assert r.remove()['restored'] and Model.compute_logits is original
print(json.dumps(dict(status='PASSED',checks=['import','cpu_tensor_bytes','nested_instance_wrapper','original_identity_restored'],devices=False)))
'''
    (local/'check.py').write_text(check);files['probe/check.py']=local/'check.py'
    hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
    remote("from pathlib import Path; p=Path("+repr(BASE)+");p.mkdir(exist_ok=True);(p/'probe').mkdir(exist_ok=True)")
    for name,path in files.items():
        remote("from pathlib import Path;import hashlib;p=Path("+repr(BASE+'/'+name)+");assert not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(hashes[name]))
        subprocess.run(['scp',str(path),'npu-dual:'+BASE+'/'+name],check=True,capture_output=True)
    code='from pathlib import Path\nimport json,hashlib,subprocess,shutil\np=Path('+repr(BASE)+')\nexpected='+repr(hashes)+'\n'
    code+='''source=Path('/home/dcat-q38-full-20261201/three-channel-kit-r2-20261210/kit')
manifest=json.loads((source/'manifest.json').read_bytes())
for n in [*manifest,'manifest.json']:
 src=source/n;dst=p/'kit-a6'/n;dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert dst.read_bytes()==src.read_bytes(),n
 else:shutil.copyfile(src,dst)
 expected['kit-a6/'+n]=hashlib.sha256(dst.read_bytes()).hexdigest()
for n,h in expected.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
identity=p/'upload-sha256.json'
if identity.exists():assert json.loads(identity.read_bytes())==expected
else:identity.write_text(json.dumps(expected,indent=2)+'\\n')
'''
    code+='image='+repr(IMAGE)+'\n'
    code+='''cmd=['docker','run','--runtime','runc','--network','none','--name','dcat-p3-observer-nodevice-r2','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/probe:/kit','-v',str(p/'probe')+':/probe:ro','-v',str(p/'kit-a6')+':/kit:ro','-v','/dev/null:/etc/ld.so.preload:ro','--entrypoint','python',image,'-P','/probe/check.py']
check_path=p/'no-device.json'
if not check_path.exists():
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
 (p/'no-device.log').write_text(result.stdout+result.stderr)
 check_path.write_text(json.dumps(dict(exit_code=result.returncode,devices=False,command=cmd))+'\\n')
assert json.loads(check_path.read_bytes())['exit_code']==0,'OBSERVER_NODEVICE_FAILED'
result=dict(prepared=True,started=False,manifest_sha256=hashlib.sha256(identity.read_bytes()).hexdigest(),no_device_passed=True)
'''
    if args.start:
        code+='''assert shutil.disk_usage('/home').free>=10*1024**3
assert not (p/'qwen38-w01').exists(),'WINDOW_ALREADY_EXISTS'
with (p/'controller.log').open('x') as log:
 child=subprocess.Popen(['python3',str(p/'run_window.py'),'qwen38','w01'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(started=True,controller_pid=child.pid)
'''
    code+='print(json.dumps(result))'
    result=json.loads(remote(code));(local/('launch.json' if args.start else 'prepare.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
