"""Read-only runtime discovery; invoked from the local workstation."""
import subprocess

PROGRAM = r'''
import subprocess,json
image='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
script="""
import importlib.util,pathlib,hashlib
p=pathlib.Path(importlib.util.find_spec('vllm_ascend').origin).parent
print('PACKAGE',p)
for name in ['worker/model_runner_v1.py','quantization/methods/w8a8_dynamic.py']:
 f=p/name
 if not f.exists():continue
 lines=f.read_text().splitlines();print('FILE',f,'SHA',hashlib.sha256(f.read_bytes()).hexdigest())
 for i,l in enumerate(lines):
  if ('def _prepare_inputs' in l or 'def execute_model' in l or 'req_indices' in l or 'pcp_size' in l or 'npu_dynamic_quant' in l or 'def apply(' in l):
   print('\\n'.join(str(j+1)+':'+lines[j] for j in range(max(0,i-2),min(len(lines),i+10))))
print('QUANT_FILES',*[str(f) for f in p.rglob('*w8a8*') if f.is_file()])
"""
r=subprocess.run(['docker','run','--rm','--runtime','runc','--network','none','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python',image,'-c',script],capture_output=True,text=True)
print(r.stdout);print(r.stderr)
'''
if __name__=='__main__':
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=PROGRAM,text=True,capture_output=True)
    print(r.stdout);print(r.stderr);r.check_returncode()
