"""Archive closed-window originals without deleting remote files."""
import argparse,hashlib,json,os,subprocess,tarfile
from pathlib import Path

def extract_verified(output):
    output=Path(output).resolve()
    if os.name=='nt' and not str(output).startswith('\\\\?\\'):
        output=Path('\\\\?\\'+str(output))
    record=json.loads((output/'collection.json').read_bytes())
    assert hashlib.sha256((output/'originals.tar.gz').read_bytes()).hexdigest()==record['archive_sha256']
    replay=output/'replay';replay.mkdir(exist_ok=True)
    with tarfile.open(output/'originals.tar.gz') as tf:
        for m in tf.getmembers():assert m.isfile() and (replay/m.name).resolve().is_relative_to(replay.resolve())
        tf.extractall(replay,filter='data')
    for name,item in record['files'].items():
        raw=(replay/name).read_bytes();assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
    return dict(local=str(output),replay=str(replay),archive_sha256=record['archive_sha256'],originals_verified=True)

def fetch(remote,output):
    if not remote.startswith('/home/dcat-q38-full-20261201/r4-') or any(p=='..' for p in Path(remote).parts):
        raise ValueError('OWNED_R2_WINDOW_REQUIRED')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    code='''import hashlib,json,pathlib,tarfile
root=pathlib.Path(ROOT).resolve();summary=json.loads((root/'summary.json').read_bytes())
assert summary['isolation_removed'] is True,'WINDOW_STILL_ACTIVE'
archive=root/'originals.tar.gz';items={}
with tarfile.open(archive,'w:gz') as tf:
 for path in sorted(root.rglob('*')):
  rel=path.relative_to(root)
  if rel.parts[0]=='venv' or rel.as_posix().startswith('source/wheels/') or path==archive or not path.is_file():continue
  assert not path.is_symlink() and path.resolve().is_relative_to(root)
  raw=path.read_bytes();items[rel.as_posix()]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());tf.add(path,arcname=rel.as_posix())
record=dict(root=str(root),status=summary['status'],archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=items)
(root/'collection.json').write_text(json.dumps(record,indent=2)+'\\n');print(json.dumps({k:v for k,v in record.items() if k!='files'}))
'''.replace('ROOT',repr(remote))
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    brief=json.loads(p.stdout)
    for name in ('originals.tar.gz','collection.json'):
        subprocess.run(['scp','npu-dual:'+remote+'/'+name,str(output/name)],check=True)
    assert hashlib.sha256((output/'originals.tar.gz').read_bytes()).hexdigest()==brief['archive_sha256']
    print(json.dumps(dict(brief,**extract_verified(output))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--remote',required=True);p.add_argument('--output',required=True);fetch(**vars(p.parse_args()))
