"""Replay immutable r2 operation JSON, joining original per-case audit explicitly."""
import copy,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from dcatpfi_tools.presentation import summary

def read(path):
 raw=path.read_text();decoder=json.JSONDecoder();values=[]
 while raw:
  start=raw.find('{')
  if start<0:break
  try:v,end=decoder.raw_decode(raw[start:])
  except ValueError:raw=raw[start+1:];continue
  values.append(v);raw=raw[start+end:]
 return values[-1]

def run():
 root=ROOT/'releases/blue-q38-a2-v1-p5-b1-20261204-r2/evidence';result=[]
 for folder in sorted(root.glob('*/row-*')):
  if not (folder/'run.json').is_file():continue
  run=json.loads((folder/'run.json').read_bytes());case=dict(row=run['row'],mechanism=run['mechanism'],operations=[])
  for verb,action in [('show','show'),('inject','enable'),('query','status'),('clean','disable')]:
   path=folder/(verb+'.stdout');v=read(path);original=copy.deepcopy(v)
   if verb=='clean':
    audit=json.loads((folder/'audit.json').read_bytes());v=dict(v,audit=audit)
   text=summary(action,v)
   if verb=='inject':assert '等待符合条件' in text[0]
   if verb=='clean':assert '可以继续服务' in text[0],(path,text)
   if verb=='query':
    s=v.get('result') or v
    if s.get('counts',{}).get('complete'):
     c=s['counts']['known_rank_total'];assert all(str(c[k]) in ' '.join(text) for k in ('applied','changed','failed'))
    assert '历史原件无来源字段' in ' '.join(text)
   assert len(text)<=7,(path,text)
   case['operations'].append(dict(action=verb,original=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),lines=text,
      audit_join=str((folder/'audit.json').relative_to(ROOT)) if verb=='clean' else None))
  result.append(case)
 assert len(result)==16,len(result)
 out=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r3-display-20261204/replay.json'
 out.write_text(json.dumps(dict(status='PASSED',cases=result,limitation='Historical request origins absent: report UNKNOWN, never infer from totals'),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('PASS:16 cases,64 operations; raw numerical evidence unchanged')
if __name__=='__main__':run()
