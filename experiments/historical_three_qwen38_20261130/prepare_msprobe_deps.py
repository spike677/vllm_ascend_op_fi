"""Install observer-only Python dependencies in a private directory, no devices."""
import subprocess
program=r'''
import pathlib,subprocess
p=pathlib.Path('/home/dcat-historical-three-20261130/msprobe-deps');p.mkdir(exist_ok=True)
script="""
import subprocess,sys,pathlib,importlib.metadata as m,json
p=pathlib.Path('/deps');(p/'constraints.txt').write_text('numpy=='+m.version('numpy')+'\\n')
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--index-url','https://pypi.tuna.tsinghua.edu.cn/simple','--retries','1','--timeout','20','--target','/deps','--constraint','/deps/constraints.txt','matplotlib==3.10.8','pandas==2.3.3','scipy==1.16.3','contourpy==1.3.2','tensorboard==2.20.0'],check=True)
(p/'installed.json').write_text(json.dumps({d.metadata['Name']:d.version for d in m.distributions(path=['/deps'])},indent=2))
"""
try:
 r=subprocess.run(['docker','run','--rm','--name','dcat-historical-msprobe-deps','--runtime','runc','--network','host','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-v',str(p)+':/deps:rw','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-c',script],capture_output=True,text=True,timeout=240)
except subprocess.TimeoutExpired:
 subprocess.run(['docker','stop','--time','10','dcat-historical-msprobe-deps'],capture_output=True);raise
(p/'install.log').write_text(r.stdout+r.stderr);print((r.stdout+r.stderr)[-4500:]);assert r.returncode==0
'''
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=program,text=True,capture_output=True)
print(r.stdout);print(r.stderr);r.check_returncode()
