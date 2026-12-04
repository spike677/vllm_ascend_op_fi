"""Syntax-check all new manual shell blocks without devices or executing them."""
import base64,hashlib,json,re,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2];doc=root/'docs/worker_core_v1/q38_a2_full_20261201/b1-r4-display-20261204'
blocks=[];files={}
for p in doc.rglob('*'):
 if p.suffix not in ('.md','.sh'):continue
 text=p.read_text(encoding='utf8');files[p.relative_to(doc).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
 for i,block in enumerate([text] if p.suffix=='.sh' else re.findall(r'```sh\n(.*?)\n```',text,re.S)):
  blocks.append(dict(path=p.relative_to(doc).as_posix(),block=i,text=block))
code='''import base64,json,pathlib,subprocess
assert not list(pathlib.Path('/dev').glob('davinci*'))
blocks=json.loads(base64.b64decode(PAYLOAD))
for b in blocks:
 p=subprocess.run(['bash','-n'],input=b['text'].encode(),capture_output=True)
 assert p.returncode==0,(b['path'],b['block'],p.stderr.decode())
print(json.dumps(dict(status='PASSED',blocks=len(blocks),device_mapped=False,commands_executed=False)))
'''.replace('PAYLOAD',repr(base64.b64encode(json.dumps(blocks).encode()).decode()))
args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','1','--memory','512m','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
outer='import subprocess;raise SystemExit(subprocess.run('+repr(args)+',input='+repr(code.encode())+').returncode)'
p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=outer.encode(),capture_output=True)
result=json.loads(p.stdout) if p.returncode==0 else dict(status='FAILED',stderr=p.stderr.decode())
result.update(files=files,exit_code=p.returncode)
(doc/'shell-syntax.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='files'}));raise SystemExit(p.returncode)
