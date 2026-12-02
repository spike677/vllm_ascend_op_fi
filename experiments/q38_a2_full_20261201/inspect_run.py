"""Bounded read-only run inspection; never print multi-megabyte raw receipts."""
import argparse,json,subprocess
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('remote');p.add_argument('--output',type=Path);a=p.parse_args()
assert a.remote.startswith('/home/dcat-q38-full-20261201/p1-') and '..' not in a.remote
code='''import pathlib,json,hashlib
root=pathlib.Path(ROOT)
def read(p):return json.loads(p.read_bytes()) if p.exists() else None
out=dict(root=str(root),controller=read(root/'summary.json'),jobs=[])
for job in sorted(root.iterdir()):
 if not job.is_dir() or job.name=='source':continue
 r=dict(case=job.name,exit=read(job/'exit.json'))
 if r['exit']:r['exit']={k:v for k,v in r['exit'].items() if k!='command'}
 ev=job/'evidence'
 pre=read(ev/'no-model-preflight.json')
 if pre:r['preflight']=dict(status=pre.get('status'),issues=pre.get('issues'))
 for name in [p.name for p in sorted(ev.glob('product_http_*.json'))]+['report.json','persistent_census.json','persistent_product.json']:
  file=ev/name
  if not file.exists():continue
  raw=file.read_bytes();data=json.loads(raw)
  if name=='persistent_census.json' and isinstance(data,list):
   r['persistent_census']=dict(path=str(file),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),rank_entries=len(data))
   continue
  r['receipt']=dict(path=str(file),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),status=data.get('status'),error=str(data.get('error'))[-1500:],source_manifest_sha256=data.get('source_manifest_sha256'),scopes=[])
  for scope in data.get('scopes',[]):
   r['receipt']['scopes'].append({k:scope[k] for k in ('scope','owner_index','owner','recovery_exact','all_positions_changed','audit') if k in scope})
  for item in data.get('mechanisms',[]):
   r.setdefault('mechanisms',[]).append(dict(mechanism=item['mechanism'],status=item.get('status'),scopes=len(item.get('scopes',[]))))
 out['jobs'].append(r)
log=root/'isolation.jsonl'
if log.exists():out['isolation']=[json.loads(x) for x in log.read_text().splitlines()]
print(json.dumps(out,indent=2))
'''.replace('ROOT',repr(a.remote))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True)
if r.returncode:raise RuntimeError(r.stderr)
data=json.loads(r.stdout)
if a.output:
    with a.output.open('x',encoding='utf8') as f:json.dump(data,f,indent=2);f.write('\n')
print(r.stdout)
