"""Fetch compact immutable evidence; retain large tensors/binaries on 124."""
import argparse,base64,hashlib,io,json,subprocess,tarfile
from pathlib import Path

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('attempt');a=ap.parse_args()
    assert a.attempt.startswith('h') and a.attempt[1:].isdigit()
    remote='''from pathlib import Path
import io,json,tarfile,base64,hashlib
root=Path('/home/dcat-blue-rows28-6-8-20261201')/ATTEMPT
buf=io.BytesIO();index={}
with tarfile.open(fileobj=buf,mode='w:gz') as tar:
 for p in sorted(root.rglob('*')):
  if not p.is_file() or 'source' in p.relative_to(root).parts or p.name=='source.tar.gz':continue
  name=p.relative_to(root).as_posix();raw=p.read_bytes()
  index[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
  if p.suffix in ('.json','.jsonl','.log','.txt') and len(raw)<30000000:
   info=tarfile.TarInfo(name);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
 raw=(json.dumps(index,indent=2)+'\\n').encode();info=tarfile.TarInfo('retained-originals.json');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
print(base64.b64encode(buf.getvalue()).decode())
'''.replace('ATTEMPT',repr(a.attempt))
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
    r.check_returncode();root=Path(__file__).parent/'evidence'/a.attempt
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(r.stdout)),mode='r:gz') as tar:
        for member in tar.getmembers():
            assert member.isfile() and (root/member.name).resolve().is_relative_to(root.resolve())
        tar.extractall(root,filter='data')
    print((root/'exit.json').read_text() if (root/'exit.json').exists() else 'RUNNING_NOT_FINAL')
