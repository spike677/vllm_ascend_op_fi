"""Test unpacked on-site export wiring from copies of already sealed A2 windows.
The V4.1 launch envelope is a CPU fixture only. No field/qualification ledger is written.
"""
from zipfile import ZipFile
from archive import BASE
from release18 import CONFIG,USAGE,F,R,sha,read,check,digest,WINDOWS,pack
from import18 import one
from pathlib import Path
import tempfile
import subprocess
import sys
import shutil

def replay(rev):
    root=BASE/('dcat-blue-1214-'+rev)
    model=rev.split('-')[0]
    receipt=read(R/(rev+'-review.json'))
    check(receipt['closed'] and receipt['archive_sha256']==digest(root/'SHA256SUMS.json'),'ARCHIVE')
    for key,h in read(root/'SHA256SUMS.json').items():
        check(Path(key).name==key and digest(root/key)==h,'FILE:'+key)
    z=F/(model+'-field18-'+CONFIG[model][1]+'.zip')
    check(receipt['zip_sha256']==digest(z),'ZIP')
    with tempfile.TemporaryDirectory() as td:
        base=Path(td)
        for n in USAGE:shutil.copyfile(F/n,base/n)
        kit=base/'kit'
        with ZipFile(z) as archive:archive.extractall(kit)
        dest=base/rev
        dest.mkdir()
        if model=='q4':
            for p in root.iterdir():
                if p.name.startswith('return-'):
                    _,i,n=p.name.split('-',2)
                    d=dest/('row-'+i)
                    d.mkdir(exist_ok=True)
                    shutil.copyfile(p,d/n)
                elif p.is_file():shutil.copyfile(p,dest/p.name)
        else:
            for p in root.glob('row*-*.json'):shutil.copyfile(p,dest/p.name)
            fixture=dict(args=read(root/'launch.json'),ref='cpu-layout-only',image='cpu-layout-only',
                         kit=digest(kit/'yellow-kit/SHA256SUMS'),increment=digest(kit/'increment/SHA256SUMS'))
            (dest/'launch.json').write_bytes(pack(fixture))
            (dest/'SHA256SUMS.json').write_bytes(pack({p.name:digest(p) for p in dest.iterdir()}))
        cli=[sys.executable,'-E','-s','-B','return18.py',model,'kit',rev]
        subprocess.run(cli+['original.txt'],check=True,cwd=base)
        a=(base/'original.txt').read_bytes()
        b=one(z,a,False)
        check(b['observed']==receipt['observed'] and b['source']=='field' and b['discovery'],'REPLAY')
        if model=='q4':
            check(b['facts_sha256']==receipt['facts_sha256'],'FORMAT')
        for k,row in b['rows'].items():
            for f in ('phases','route','site','version'):
                check(row[f]==receipt['rows'][k][f],'MISMATCH:'+k+':'+f)
        if model=='q4':
            damage=next(dest.glob('row-*/result.json'))
        else:damage=next(dest.glob('row*-result.json'))
        damage.write_bytes(damage.read_bytes()+b' ')
        res=subprocess.run(cli+['invalid.txt'],capture_output=True,cwd=base)
        check(res.returncode and b'ValueError: SHA:' in res.stderr and not (base/'invalid.txt').exists(),'DIGEST_GUARD')
        return dict(rows=b['observed'],discovery=b['discovery'],zip_sha256=b['zip_sha256'],
                    reference_sha256=receipt['facts_sha256'],simulated_launch_envelope=model!='q4',changed_file_rejected=True)

def main():
    runs={rev:replay(rev) for windows in WINDOWS.values() for rev in windows}
    result=dict(replay=runs,entry_sha256={n:digest(F/n) for n in USAGE},script_sha256=digest(Path(__file__)),
                scope='CPU data layout only, archived A2 per-row facts',qualification_granted=False)
    (R/'roundtrip18.json').write_bytes(pack(result))
    print('PASSED',sum(len(v['rows']) for v in runs.values()),'offline export/import, damaged copies rejected')

if __name__=='__main__':main()
