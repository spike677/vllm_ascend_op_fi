"""No-device check of the r2 wheel-only host and stable Worker entry point."""
import argparse,base64,hashlib,io,json,subprocess,tarfile
from pathlib import Path

IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
REPO=Path(__file__).resolve().parents[2]

def run(candidate,optional,output):
    candidate,optional,output=map(Path,(candidate,optional,output))
    files={p.relative_to(candidate).as_posix():p.read_bytes() for p in candidate.rglob('*') if p.is_file() and p.name!='source.zip'}
    files['optional/'+optional.name]=optional.read_bytes()
    files['check_install.py']=(REPO/'tools/check_q38_candidate_install.py').read_bytes()
    files['typical-rows.json']=(REPO/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes()
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tf:
        for name,raw in files.items():
            info=tarfile.TarInfo(name);info.size=len(raw);tf.addfile(info,io.BytesIO(raw))
    code='''import base64,io,json,os,pathlib,subprocess,sys,tarfile,importlib,importlib.metadata
root=pathlib.Path('/tmp/r2-install');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
site=pathlib.Path('/opt/dcat-r2')
wheels=list((root/'wheels').glob('*.whl'))+list((root/'optional').glob('*.whl'));assert len(wheels)==4
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(site),*[str(p) for p in wheels]],check=True)
assert not list(pathlib.Path('/dev').glob('davinci*'))
os.environ['PYTHONPATH']=str(site);sys.path.insert(0,str(site))
host="import sys,json; from dcatpfi_tools.serving import serve; from dcatpfi_tools.serving_config import descriptors_for,config_for; rows=json.load(open(sys.argv[1]))['rows']; [config_for(r['mechanism'],descriptors_for([r['mechanism']],r['profile'])[r['mechanism']]) for r in rows if r.get('mechanism')]; assert 'torch' not in sys.modules; print('HOST_NO_TORCH_REQUIRED')"
subprocess.run([sys.executable,'-c',host,str(root/'typical-rows.json')],env=os.environ,check=True,cwd='/tmp')
subprocess.run([sys.executable,str(root/'check_install.py'),'--site',str(site),'--candidate',str(root),'--output',str(root/'install.json')],check=True,env=os.environ,cwd='/tmp')
from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension
assert callable(DemonCATWorkerExtension.demoncat_deployment_control)
assert not hasattr(DemonCATWorkerExtension,'suite_control')
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import implementation_identity
origins={}
for name in ('dcatpfi_tools.serving','dcatpfi_tools.serving_start','dcatpfi_tools.service_index','dcatpfi_effect.cli','demoncat.runtime.vllm_ascend.worker_extension.deployment_extension','demoncat.runtime.vllm_ascend.worker_extension.deployment_startup'):
 p=pathlib.Path(importlib.import_module(name).__file__).resolve();assert p.is_relative_to(site);origins[name]=str(p)
eps=importlib.metadata.entry_points()
assert any(e.name=='dcatpfi-host' and e.value=='dcatpfi_tools.serving_start:main' for e in eps.select(group='console_scripts'))
assert any(e.name=='demoncat_deployment' and e.value.endswith('deployment_startup:register') for e in eps.select(group='vllm.general_plugins'))
assert not any(n in sys.modules for n in ('b1_extension','b1_service','shared_profile_control'))
result=json.loads((root/'install.json').read_bytes());result.update(device_mapped=False,runtime_sha256=implementation_identity(),stable_entry_origins=origins,host_without_torch=True)
print('R2_INSTALL='+json.dumps(result))
'''.replace('PAYLOAD',repr(base64.b64encode(archive.getvalue()).decode()))
    command=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python',IMAGE,'-']
    remote='import subprocess,base64\nraise SystemExit(subprocess.run('+repr(command)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    proc=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    stdout=proc.stdout.decode(errors='replace');stderr=proc.stderr.decode(errors='replace')
    line=next((s for s in stdout.splitlines() if s.startswith('R2_INSTALL=')),None)
    result=json.loads(line[len('R2_INSTALL='):]) if line else dict(passed=False)
    result.update(exit_code=proc.returncode,device_mapped=False,image=IMAGE,stdout=stdout,stderr=stderr,
                  inputs={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('stdout','stderr','inputs','persistent_implementations','stable_entry_origins','entries','imports')}))
    if proc.returncode:print((stdout+stderr)[-3500:])
    return proc.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('candidate','optional','output'):p.add_argument('--'+k,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
