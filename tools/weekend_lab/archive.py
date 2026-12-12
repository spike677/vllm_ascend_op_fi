"""Fetch only a closed run, pin hashes of original bytes, never overwrite a receipt."""
import subprocess,tarfile,sys,io,json,hashlib
from prepare import ROOT,remote
from pathlib import Path
BASE=ROOT/'.codex-tmp/weekend-1212'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def archive(label):
    assert label.replace('-','').isalnum()
    name='dcat-blue-'+label
    path='/home/dcat-q38-full-20261201/'+name
    text=remote("""import os,json,hashlib
os.chdir(%r)
assert json.load(open('state.json'))['closed']
print(hashlib.sha256(open('SHA256SUMS.json','rb').read()).hexdigest())"""%path).strip()
    p=BASE/name
    p.mkdir(exist_ok=True,parents=True)
    if not (p/'SHA256SUMS.json').exists():
        raw=subprocess.check_output(['ssh','npu-dual','tar','-C',path,'-czf','-','.'])
        with tarfile.open(mode='r:gz',fileobj=io.BytesIO(raw)) as t:
            for member in t:
                if not member.isfile():continue
                f=member.name.removeprefix('./')
                if '/' in f or f.startswith('.') or ':' in f or chr(92) in f:continue
                b=t.extractfile(member).read()
                if (p/f).exists():assert (p/f).read_bytes()==b
                else:(p/f).write_bytes(b)
    sums=(p/'SHA256SUMS.json').read_bytes()
    assert sha(sums)==text
    files=json.loads(sums)
    for f,h in files.items():
        assert Path(f).name==f and sha((p/f).read_bytes())==h,f
    print(label,len(files),text)
if __name__=='__main__':archive(sys.argv[1])
