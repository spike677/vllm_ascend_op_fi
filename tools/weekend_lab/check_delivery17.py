"""Check the published bytes, including the separate Q4 launch and return scripts."""
import json,sys,tempfile,zipfile
from pathlib import Path
from pack_field17 import OUT,ROOT,GROUPS,sha,pack
from fieldtrial_1214 import build

C=OUT/'field-candidates'
sys.path.insert(0,str(C))
from start_q4 import plan,PIN
def check(hashes):
    files={}
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        m=base/'model'
        m.mkdir()
        for model,h in hashes.items():
            path=next((ROOT/'.codex-tmp').glob(model+'-field-dev-'+h[:12]+'.zip'))
            assert sha(path.read_bytes())==h
            files[path.name]=path.read_bytes()
            dst=base/model
            with zipfile.ZipFile(path) as z:
                assert all(dst in (dst/k).resolve().parents for k in z.namelist())
                z.extractall(dst)
            for sums in dst.rglob('SHA256SUMS'):
                for line in sums.read_text().splitlines():
                    digest,key=line.split()
                    assert sha((sums.parent/key).read_bytes())==digest
        kit=base/'q4'
        rows=json.loads((kit/'rows.json').read_bytes())
        assert len(rows)==41 and sum(bool(x['profile']) for x in rows)==28
        for g,ids in GROUPS.items():
            src,port,cmd=plan(kit,m,base/'trial',g,[2,5],'dcat-q4-test')
            assert json.loads((src/'qkv-site.json').read_bytes())['rows']==ids
            assert cmd.count(PIN)==1 and str(port) in cmd and str(m)+':/model:ro' in cmd
            if g=='qfollow-r3':
                ref=json.loads(build('q4','fieldtrial-r2')[1]['launch.json'])
                assert ref[ref.index(PIN)+2:]==cmd[cmd.index(PIN)+2:]
        for g,devices,evidence in [('qbatch-r2',[5,5],base/'s'),('../profiles',[2,5],base/'s'),('qbatch-r2',[2,5],m/'test')]:
            try:plan(kit,m,evidence,g,devices,'dcat-q4-test')
            except ValueError:pass
            else:raise AssertionError('UNSAFE_PLAN')
        for name,b in files.items():
            f=C/name
            if not f.exists():f.write_bytes(b)
            assert sha(f.read_bytes())==sha(b)
    for name in ['start_q4.py','return_q4.py']:files[name]=(C/name).read_bytes()
    (C/'SHA256SUMS').write_bytes(''.join(sha(b)+'  '+n+'\n' for n,b in sorted(files.items())).encode())
if __name__=='__main__':
    check(dict(q4=json.loads((OUT/'q4-field17-install.json').read_bytes())['zip_sha256'],
               v41=json.loads((ROOT/'.codex-tmp/weekend-1212/dcat-blue-1214-v41-dsfield-r1/package.json').read_bytes())['package_sha256']))
