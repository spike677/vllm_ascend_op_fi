"""Read-only compact polling and immutable local collection of h-series evidence."""
import base64,hashlib,json,pathlib,subprocess,sys
attempt=sys.argv[1];assert attempt.startswith('h') and attempt[1:].isdigit()
fetch='--fetch' in sys.argv
code=r'''
from pathlib import Path
import json,base64
p=Path('/home/dcat-historical-three-20261130')/ATTEMPT
if FETCH:
 assert (p/'exit.json').exists(),'RUN_NOT_FINISHED'
 files={}
 for f in p.rglob('*'):
  if f.is_file() and 'source' not in f.relative_to(p).parts and f.stat().st_size<64*1024*1024:
   files[str(f.relative_to(p))]=base64.b64encode(f.read_bytes()).decode()
 print(json.dumps(files))
else:
 out={}
 for name in ['exit.json','evidence/report.json']:
  f=p/name
  if f.exists():
   r=json.loads(f.read_text());out[name]={k:r.get(k) for k in ['status','error','exit_code','isolation_removed','warmup_passed','recovery_exact','fault_answer_repeat_exact']}
   if 'runs' in r:out['stages']=[v['stage'] for v in r['runs']]
 for name in ['process.log','evidence/http-server.log','isolation.jsonl']:
  f=p/name
  if f.exists():out[name]=f.read_text(errors='replace').splitlines()[-5:]
 print(json.dumps(out))
'''.replace('ATTEMPT',repr(attempt)).replace('FETCH',repr(fetch))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True,encoding='utf-8')
if r.returncode:print(r.stderr);r.check_returncode()
data=json.loads(r.stdout)
if fetch:
 root=pathlib.Path(__file__).parent/'evidence'/attempt
 manifest={}
 for name,encoded in data.items():
  raw=base64.b64decode(encoded);p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists():assert p.read_bytes()==raw,'LOCAL_EVIDENCE_WOULD_CHANGE:'+name
  else:p.write_bytes(raw)
  manifest[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 (root/'fetch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(dict(files=len(manifest),report=manifest.get('evidence/report.json'))))
else:print(json.dumps(data,ensure_ascii=True,indent=2))
