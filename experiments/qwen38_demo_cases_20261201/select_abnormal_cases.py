"""Select existing abnormal inference cases without rerunning or changing originals."""
import hashlib,json,re,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'selected'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,d):p.write_bytes((json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode())
def main():
 OUT.mkdir(exist_ok=True)
 records=[]
 for case,h in [('C1','h22'),('C2','h23')]:
  source=ROOT/'artifacts'/(h+'-msprobe-mix-prefill-decode1.zip')
  dest=OUT/(h+'-P1-msprobe-mix-prefill-decode1.zip')
  with zipfile.ZipFile(source) as z:
   old=json.loads(z.read('MANIFEST.json'));parts={}
   for n in z.namelist():
    if n=='MANIFEST.json':continue
    m=re.search(r'msprobe_rank([01])/step(\d+)/rank([01])/',n)
    if m:
     assert m[1]==m[3]
     if int(m[2]) not in (0,1,8,9):continue
    else:assert n in ('msprobe_config_rank0.json','msprobe_config_rank1.json','source_manifest.json'),n
    b=z.read(n);assert sha(b)==old[n]['sha256'] and len(b)==old[n]['bytes'];parts[n]=b
   assert len([n for n in parts if n.endswith('/dump.json')])==8
   manifest={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(parts.items())}
   parts['MANIFEST.json']=(json.dumps(manifest,indent=2)+'\n').encode()
   with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as out:
    for n,b in sorted(parts.items()):
     info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;out.writestr(info,b)
   with zipfile.ZipFile(dest) as out:
    assert out.testzip() is None
    for n in manifest:assert out.read(n)==z.read(n)
  raw=(ROOT/'evidence'/h/'evidence/report.json').read_bytes();receipt=json.loads(raw)
  rows={x['stage']:x for x in receipt['runs']}
  outputs={p:rows[p]['outputs'][0] for p in ('baseline','fault','fault_repeat','off','health')}
  ans=lambda p:(outputs[p]['choices'][0]['text'],outputs[p]['choices'][0]['token_ids'])
  assert ans('fault')!=ans('baseline') and ans('fault')==ans('fault_repeat')
  assert ans('baseline')==ans('off')==ans('health')
  metrics=json.loads((ROOT/'artifacts'/(h+'-tensor-effects.json')).read_bytes())
  review=ROOT/'artifacts'/(h+'-review.json');assert json.loads(review.read_bytes())['passed']
  evidence=OUT/(h+'-P1-evidence.json')
  write(evidence,dict(case=case,attempt=h,question=1,prompt=receipt['prompts'][0],max_tokens=4,
    scope='Existing P1 from original four-question execution; not a newly rerun standalone service',
    report_sha256=sha(raw),review=dict(path='../artifacts/'+review.name,sha256=sha(review.read_bytes())),
    outputs=outputs,**{key:[x for x in metrics[key] if x['request_index']==0] for key in ('effects','recovery','transparency','sampling')}))
  records.append(dict(case=case,attempt=h,selected_questions=[1],source=dict(path='../artifacts/'+source.name,sha256=sha(source.read_bytes())),
    zip=dict(path=dest.name,bytes=dest.stat().st_size,sha256=sha(dest.read_bytes())),
    evidence=evidence.name,steps=dict(baseline=[0,1],fault=[8,9]),ranks=[0,1],layers=64))
 source=ROOT/'artifacts/h26-msprobe-mix-prefill-decode2.zip'
 records.append(dict(case='C3',attempt='h26',selected_questions=list(range(1,9)),abnormal_questions=[1,2,3,4,5,6,8],normal_context_question=7,
  zip=dict(path='../artifacts/'+source.name,bytes=source.stat().st_size,sha256=sha(source.read_bytes())),
  reason='Keep original eight-request execution context and whole-batch statistics; Q7 is context, not an abnormal case.',
  steps=dict(baseline=[0,1,2],fault=[3,4,5]),ranks=[0,1],layers=64))
 write(OUT/'selection.json',dict(schema='qwen38.abnormal_selection.v1',cases=records,originals_unchanged=True))
 paths=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS')+[Path(__file__)]
 (OUT/'SHA256SUMS').write_bytes(''.join(sha(p.read_bytes())+'  '+(p.name if p.parent==OUT else '../'+p.name)+'\n' for p in paths).encode())
 print(json.dumps(records,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
