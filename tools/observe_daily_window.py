"""Read window state, optionally download sealed evidence; never control service."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('window');p.add_argument('--tail',action='store_true');p.add_argument('--archive',action='store_true');a=p.parse_args()
    assert a.window.startswith('w') and a.window[1:].isdigit()
    base='/home/dcat-q38-full-20261201/daily-20261209/'+a.window
    code='import pathlib,json,hashlib,tarfile; p=pathlib.Path('+repr(base)+')\n'
    code+='s=json.loads((p/"state.json").read_bytes());result=dict(state=s)\n'
    if a.tail:
        code+='result["server_tail"]=(p/"server.log").read_text(errors="replace")[-3500:] if (p/"server.log").exists() else ""\n'
    if a.archive:
        code+='''assert s['window_closed'] and s['isolation_removed'],'WINDOW_STILL_ACTIVE'
hashes=json.loads((p/'SHA256SUMS.json').read_bytes())
for n,h in hashes.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
out=p.with_name(p.name+'-originals.tar.gz')
if not out.exists():
 with tarfile.open(out,'w:gz') as t:t.add(p,arcname=p.name)
result['archive']=dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(hashes))
'''
    code+='print(json.dumps(result))'
    r=json.loads(remote(code));folder=ROOT/'.codex-tmp/daily-20261209'/a.window;folder.mkdir(parents=True,exist_ok=True)
    (folder/'observed-state.json').write_text(json.dumps(r['state'],indent=2)+'\n')
    if a.archive:
        archive=folder/'originals.tar.gz'
        subprocess.run(['scp','npu-dual:'+r['archive']['path'],str(archive)],check=True,capture_output=True)
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==r['archive']['sha256']
        target=folder/'originals';target.mkdir(exist_ok=True)
        with tarfile.open(archive) as t:t.extractall(target,filter='data')
        manifest=json.loads((target/a.window/'SHA256SUMS.json').read_bytes())
        for n,h in manifest.items():assert hashlib.sha256((target/a.window/n).read_bytes()).hexdigest()==h,n
        (folder/'download-receipt.json').write_text(json.dumps(r['archive'],indent=2)+'\n')
    print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':main()
