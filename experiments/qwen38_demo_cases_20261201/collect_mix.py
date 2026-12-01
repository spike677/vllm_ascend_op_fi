"""Collect completed attempts; public ZIP contains statistics, never raw reports."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile
import tarfile

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
    assert a.attempt.startswith('h') and a.attempt[1:].isdigit()
    code=r'''
from pathlib import Path
import gzip,hashlib,json,zipfile,re,tarfile
root=Path('/home/dcat-historical-three-20261130')/ATTEMPT
assert (root/'exit.json').exists(), 'RUN_NOT_FINISHED'
out=root/'public';out.mkdir(exist_ok=True)
receipt=json.loads((root/'evidence/report.json').read_text())
steps=receipt.get('capture_steps',2 if receipt.get('capture_scope')=='prefill_decode1' else 1)
limit=(2 if receipt['case']=='alias_g22' else 8)*steps
files={}
for f in (root/'evidence').rglob('*.json'):
 rel=f.relative_to(root/'evidence').as_posix()
 if rel.startswith('msprobe_rank') or rel.startswith('msprobe_config_rank'):
  match=re.search(r'/step(\d+)/',rel)
  if limit is not None and match and int(match[1])>=limit:continue
  files[rel]=f.read_bytes()
files['source_manifest.json']=(root/'source/source_manifest.json').read_bytes()
manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}
files['MANIFEST.json']=(json.dumps(manifest,indent=2)+'\n').encode()
receipt=json.loads((root/'evidence/report.json').read_text())
suffix='prefill-decode'+str(steps-1) if steps>1 else 'first-token'
z=out/(ATTEMPT+'-msprobe-mix-'+suffix+'.zip')
if not z.exists():
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
  for n,b in sorted(files.items()):
   info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
   archive.writestr(info,b)
raw=root/'evidence/report.json';gz=root/'report.json.gz'
if raw.exists() and not gz.exists():gz.write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
paths=[z,root/'exit.json',root/'isolation.jsonl',root/'release',gz]
if (root/'evidence/tensors').exists():
 tensor_archive=root/'tensor-evidence.tar.gz'
 if not tensor_archive.exists():
  with tarfile.open(tensor_archive,'w:gz') as tar:
   for f in sorted((root/'evidence/tensors').rglob('*.bin')):tar.add(f,arcname=f.relative_to(root).as_posix(),recursive=False)
 paths.append(tensor_archive)
result=[]
for f in paths:
 if f.exists():result.append(dict(path=str(f),name=f.name,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),run_status=receipt['status']))
if raw.exists():result.append(dict(path=str(raw),name='raw_report',bytes=raw.stat().st_size,sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
print(json.dumps(result))
'''.replace('ATTEMPT',repr(a.attempt))
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True)
    if r.returncode:raise RuntimeError(r.stderr)
    records=json.loads(r.stdout)
    local=HERE/'evidence'/a.attempt;local.mkdir(exist_ok=True,parents=True)
    public=HERE/'artifacts';public.mkdir(exist_ok=True)
    for record in records:
        if record['name']=='raw_report':continue
        target=(public if record['name'].endswith('.zip') and record.get('run_status')=='COMPLETED_PENDING_REVIEW' else local)/record['name']
        if not target.exists():
            result=subprocess.run(['scp','npu-dual:'+record['path'],str(target)],capture_output=True)
            if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
        assert target.stat().st_size==record['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==record['sha256']
        if target.suffix=='.zip':
            with zipfile.ZipFile(target) as z:
                assert z.testzip() is None
                for name,expected in json.loads(z.read('MANIFEST.json')).items():
                    raw=z.read(name)
                    assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256']
        if target.name=='tensor-evidence.tar.gz':
            with tarfile.open(target,'r:gz') as tar:
                for member in tar.getmembers():
                    dest=(local/member.name).resolve()
                    assert member.isfile() and dest.is_relative_to(local.resolve()) and dest.suffix=='.bin'
                    raw=tar.extractfile(member).read();dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():assert dest.read_bytes()==raw
                    else:dest.write_bytes(raw)
        if target.name=='report.json.gz':
            raw=gzip.decompress(target.read_bytes());dest=local/'evidence/report.json';dest.parent.mkdir(exist_ok=True)
            if dest.exists():assert dest.read_bytes()==raw
            else:dest.write_bytes(raw)
    (local/'collection.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
