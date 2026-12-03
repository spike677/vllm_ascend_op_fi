"""Run the exact prepared B.1 harness with installed wheels, without devices."""
import argparse,base64,hashlib,json,subprocess
from pathlib import Path

def run(prepared,output):
    prepared=Path(prepared);raw=(prepared/'input.tar.gz').read_bytes()
    setup='''import base64,io,json,os,pathlib,subprocess,sys,tarfile
root=pathlib.Path('/tmp/b1-preflight');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as t:
 for m in t.getmembers():assert m.isfile() and (root/m.name).resolve().is_relative_to(root)
 t.extractall(root)
assert not list(pathlib.Path('/dev').glob('davinci*'))
wheels=list((root/'installed-candidate/wheels').glob('*.whl'))+list((root/'optional-wheel').glob('*.whl'));assert len(wheels)==4
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target','/opt/dcat-rf',*[str(p) for p in wheels]],check=True)
paths=['/opt/dcat-rf',str(root/'reference_host'),str(root),*[str(root/'experiments'/p) for p in ('q38_a2_full_20261201','worker_core_v11_20261118','blue_rows14_40_38_20261201','blue_rows28_6_8_20261201')]]
os.environ['PYTHONPATH']=os.pathsep.join(paths)+os.pathsep+os.environ.get('PYTHONPATH','');sys.path[:0]=paths
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0' # CPU import check, never used in NPU launch
import importlib,inspect
checks=[]
for name in ('b1_extension','b1_probe','b1_service','b1_host_driver','b1_controller','b1_demo_controller'):
 importlib.import_module(name);checks.append('import:'+name)
from b1_controller import runtime_environment
subprocess.run(['/bin/bash','-c','set -eu\\n'+runtime_environment(paths)+"python -c 'import acl; print(acl.__file__)'"],check=True)
checks.append('exact-launch-cann-environment-import-acl')
from demoncat.runtime.vllm_ascend.worker_extension.product_cli import TrustedProductSession
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
for cls in (ProductClient,PersistentProductClient):
 for method in ('capabilities','readiness','request','enable','disable','detach'):assert callable(getattr(cls,method,None))
assert 'authorize_operator' in inspect.signature(TrustedProductSession).parameters
from shared_profile_sites import config_for,serial_descriptors
from shared_profile_control import persistent_factories
names=['18.api_half','external.row14_int8_token_post','external.module_input_gain','18.variance_under4']
specs=serial_descriptors(names,persistent_factories(),'text_1024_tokens4')
for name in names:assert config_for(name,specs[name]).mechanism==name
checks.append('four-real-product-configs')
from b1_service import frontend_entries
reference=json.loads((root/'b1/reference.json').read_bytes())
caps={r['l3']['mechanism']:[dict(registration_sha256='a'*64,admission_record_sha256='b'*64,range=r['environment']['range'])] for r in reference['records']}
assert len(frontend_entries(reference,caps,'normal'))==49
assert frontend_entries(reference,caps,'unverified')==[]
checks.append('all49-real-reference-frontend-fields')
sys.path.insert(0,str(root/'tests/product_tools'))
import unittest
transport=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_b1_http'))
assert transport.testsRun==1 and transport.wasSuccessful() and not transport.skipped
checks.append('real-unix-http-get-post-no-device')
shell_transport=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_b1_demo_shell'))
assert shell_transport.testsRun==1 and shell_transport.wasSuccessful() and not shell_transport.skipped
checks.append('real-curl-body-http-and-transport-failure')
view_test=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_b1_control_view'))
assert view_test.testsRun==2 and view_test.wasSuccessful()
checks.append('bounded-control-view-preserves-counts-failure-and-recovery')
archive_test=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_b1_measurement_archive'))
assert archive_test.testsRun==1 and archive_test.wasSuccessful()
checks.append('measurement-control-archive-preserves-numeric-objects')
for name in ('dcat','dcatpfi-registry','demo.sh'):
 path=root/'tools/legacy-cfe-bin'/name;assert b'\\r' not in path.read_bytes();subprocess.run(['/bin/sh','-n',str(path)],check=True);checks.append('shell:'+name)
for module in ('dcatpfi_tools.legacy_entry','dcatpfi_effect.host','demoncat.runtime.vllm_ascend.worker_extension.product_host'):
 assert pathlib.Path(importlib.import_module(module).__file__).resolve().is_relative_to('/opt/dcat-rf')
checks.append('installed-import-origins')
subprocess.run([sys.executable,str(root/'tools/check_q38_candidate_install.py'),'--site','/opt/dcat-rf','--candidate',str(root/'installed-candidate'),'--output',str(root/'install.json')],check=True)
checks.append('product-install-bytes')
print('B1_PREFLIGHT='+json.dumps(dict(status='PASSED',checks=checks,device_mapped=False,install=json.loads((root/'install.json').read_bytes()))))
'''.replace('PAYLOAD',repr(base64.b64encode(raw).decode()))
    args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
    remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(setup.encode()).decode())+')).returncode)'
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    line=next((s for s in p.stdout.decode(errors='replace').splitlines() if s.startswith('B1_PREFLIGHT=')),None)
    result=json.loads(line[len('B1_PREFLIGHT='):]) if line else dict(status='FAILED')
    result.update(exit_code=p.returncode,archive_sha256=hashlib.sha256(raw).hexdigest(),stdout=p.stdout.decode(errors='replace'),stderr=p.stderr.decode(errors='replace'))
    Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('stdout','stderr')}));return p.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--output',required=True)
    raise SystemExit(run(**vars(p.parse_args())))
