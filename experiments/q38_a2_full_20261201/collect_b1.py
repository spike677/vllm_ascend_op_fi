"""Collect bounded B.1 originals after the controller released isolation."""
import argparse,hashlib,io,json,re,subprocess,tarfile
from pathlib import Path

def collect(remote_root,prepared,output):
    if not re.fullmatch(r'/home/dcat-q38-full-20261201/b1-[0-9]+',remote_root):raise ValueError('B1_KNOWN_ROOT_REQUIRED')
    output=Path(output);prepared=Path(prepared)
    if output.exists():raise ValueError('B1_NEW_ORIGINALS_DIRECTORY_REQUIRED')
    launch=json.loads((prepared/'launch.json').read_bytes())
    if launch['root']!=remote_root:raise ValueError('B1_LAUNCH_ROOT_CHANGED')
    script='''from pathlib import Path
import io,json,sys,tarfile
r=Path(ROOT);summary=json.loads((r/'summary.json').read_bytes())
assert summary.get('isolation_removed') is True
files=[p for p in r.iterdir() if p.is_file()]+[p for p in (r/'evidence').rglob('*') if p.is_file()]
files += [r/'source/source-manifest.json',r/'source/release-provenance.json']
assert sum(p.stat().st_size for p in files)<536870912
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w:gz') as t:
 for p in files:
  assert not p.is_symlink() and p.resolve().is_relative_to(r)
  t.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
sys.stdout.buffer.write(b.getvalue())
'''.replace('ROOT',repr(remote_root))
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=script.encode(),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    output.mkdir(parents=True)
    (output/'originals.tar.gz').write_bytes(p.stdout)
    with tarfile.open(fileobj=io.BytesIO(p.stdout),mode='r:gz') as t:
        for item in t.getmembers():
            target=output/item.name
            if not item.isfile() or not target.resolve().is_relative_to(output.resolve()):raise ValueError('B1_ARCHIVE_PATH_ESCAPE')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(t.extractfile(item).read())
    manifest=output/'source/source-manifest.json'
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=launch['source_manifest_sha256']:raise ValueError('B1_WINDOW_SOURCE_CHANGED')
    result=dict(remote_root=remote_root,archive_sha256=hashlib.sha256(p.stdout).hexdigest(),source_manifest_sha256=launch['source_manifest_sha256'],status='ORIGINALS_COLLECTED_NOT_QUALIFIED')
    (output/'collection.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('remote-root','prepared','output'):p.add_argument('--'+name,required=True)
    print(json.dumps(collect(**vars(p.parse_args()))))
