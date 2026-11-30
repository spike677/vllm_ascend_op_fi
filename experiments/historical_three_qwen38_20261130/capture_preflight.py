"""No-device msprobe import/capture preflight in the actual 0.26 image."""
import subprocess
program=r'''
import pathlib,subprocess,json
root=pathlib.Path('/home/dcat-historical-three-20261130/msprobe-preflight-r4');root.mkdir(exist_ok=False)
script="""
import sys
sys.path.append('/observerdeps')
import json,pathlib,torch,inspect,hashlib
from msprobe.pytorch import PrecisionDebugger
root=pathlib.Path('/evidence')
config={'task':'statistics','level':'L1','rank':[],'step':[],'dump_path':'/evidence/observation','async_dump':False,'statistics':{'scope':[],'list':[],'data_mode':['all'],'summary_mode':'statistics'}}
(root/'config.json').write_text(json.dumps(config))
d=PrecisionDebugger(config_path=str(root/'config.json'))
x=torch.tensor([[1.,2.],[3.,4.]])
d.start(rank_id=0);y=torch.add(x,2.);z=torch.mul(y,3.);d.stop();d.step()
assert torch.equal(z,torch.tensor([[9.,12.],[15.,18.]]))
files=list((root/'observation').rglob('dump.json'));assert files
data=json.loads(files[0].read_text());assert len(data['data'])>=2
print(json.dumps({'status':'PASSED','torch':torch.__version__,'debugger_source':inspect.getsourcefile(PrecisionDebugger),'nodes':len(data['data']),'files':[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()]}))
"""
args=['docker','run','--rm','--runtime','runc','--network','none','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-e','PYTHONPATH=/msprobe_packages','-e','PYTHONDONTWRITEBYTECODE=1','-v','/home/batch-scale-dynamic-msprobe-20261023/python_packages/msprobe:/msprobe_packages/msprobe:ro','-v','/home/dcat-historical-three-20261130/msprobe-deps:/observerdeps:ro','-v',str(root)+':/evidence:rw','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-c',script]
r=subprocess.run(args,capture_output=True,text=True,timeout=180)
(root/'cpu.log').write_text(r.stdout+r.stderr);print(r.stdout[-5000:]);print(r.stderr[-2500:]);assert r.returncode==0
'''
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=program,text=True,capture_output=True)
print(r.stdout);print(r.stderr);r.check_returncode()
