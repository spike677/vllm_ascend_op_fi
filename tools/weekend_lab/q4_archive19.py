"""Transfer only no-device receipts, public source and selected symbol tables to the local archive."""
import hashlib
import json
import shlex
import sys
import tarfile
from pathlib import Path
import subprocess as sp

from q4_preflight19 import D, CONFIG, REMOTE, read, check, sha
sys.path.insert(0,str(D.parent))
from framework_image_extract import digest, verify

def folder(zone, attempt):
    profile=read(CONFIG)['profiles'][zone]
    return (Path('D:/CodexArchives/framework-images')/
            (profile['official_reference'].split(':')[-1]+'-'+profile['arm64_manifest'][7:19])/attempt)

def capture(zone, attempt):
    base=folder(zone,attempt)
    base.mkdir(parents=True,exist_ok=True)
    src=REMOTE+'/'+zone+'-'+attempt
    pack=base/'audit.tar.gz'
    if not (base/'remote.sha256').exists():
        job="""from pathlib import Path
import sys,tarfile,hashlib
r=Path(sys.argv[1])
files=['identity.json','native.json','source.json','plan.json','preflight.json','capture/manifest.json','capture/sources.tar.gz']
p=r/'audit.tar.gz'
if not p.exists():
    for n in files:
        f=r/'out'/n
        if not f.is_file() or f.is_symlink():raise RuntimeError(n)
    with tarfile.open(p,'x:gz',compresslevel=1) as t:
        for n in files:t.add(r/'out'/n,arcname=n)
print(hashlib.sha256(p.read_bytes()).hexdigest())
"""
        line=sp.check_output(['ssh','-o','BatchMode=yes','npu-dual',shlex.join(['python3','-c',job,src])],timeout=180).decode().strip()
        check(len(line)==64,'ARCHIVE')
        (base/'remote.sha256').write_text(line+'\n')
    if not pack.exists():
        tmp=base/'audit.transfer'
        sp.run(['scp','-q','-o','BatchMode=yes','npu-dual:'+src+'/audit.tar.gz',str(tmp)],check=True,timeout=600)
        check(digest(tmp)==(base/'remote.sha256').read_text().strip(),'TRANSFER')
        tmp.rename(pack)
    check(digest(pack)==(base/'remote.sha256').read_text().strip(),'PC_FILE')
    with tarfile.open(pack) as tar:
        seen=set()
        for member in tar:
            target=base/member.name
            check(member.isfile() and base.resolve() in target.resolve().parents and '..' not in target.parts and member.name not in seen,'NAME')
            seen.add(member.name)
            b=tar.extractfile(member).read()
            if not target.exists():
                target.parent.mkdir(exist_ok=True)
                with target.open('xb') as f:f.write(b)
            check(digest(target)==sha(b),'LOCAL_FILE')
    proof=verify(base/'capture')
    proof.update(receipts_sha256=digest(pack),files_set={n:digest(base/n) for n in sorted(seen)})
    check(read(base/'identity.json')['zone']==zone,'ZONE')
    print(zone,proof['files'],proof['status'],proof['receipts_sha256'])
    (base/'pc.json').write_bytes((json.dumps(proof,sort_keys=True,indent=2)+'\n').encode())

if __name__=='__main__':
    import re
    check(sys.argv[1] in ('a2','a3') and re.fullmatch('r[0-9]+',sys.argv[2]),'ARGS')
    capture(*sys.argv[1:])
