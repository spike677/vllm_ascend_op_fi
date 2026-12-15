"""Review only completed live windows. Their original bytes stay in the local archive."""
from archive import BASE
from import18 import F,O,check,record,sha,pack
from return18 import export,package
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

def read(p):return json.loads(p.read_bytes())

def live(rev):
    name='dcat-blue-1214-'+rev
    m=rev.split('-')[0]
    root=BASE/name
    original=read(root/'SHA256SUMS.json')
    inputs=read(O/(name+'-input.json'))['files']
    for source in (original,inputs):
        for k,v in source.items():
            check(Path(k).name==k and sha((root/k).read_bytes())==v,'ARCHIVE:'+k)
    state=read(root/'state.json')
    check(state['phase']=='FINISHED' and state['closed'] is True,'UNFINISHED')
    info=read(root/'package.json')
    h=info['sha256' if m=='q4' else 'package_sha256']
    z=F/(m+'-field18-'+h[:12]+'.zip')
    check(sha(z.read_bytes())==h,'ZIP')
    dest=BASE.parent/'blue18'
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder,ZipFile(z) as src:
        kit=Path(folder)
        src.extractall(kit)
        if m=='q4':
            ids=info['rows']
            if info['profile']=='qvision-r1':
                import base64
                part=read(root/'request.json')['messages'][0]['content'][0]['image_url']['url']
                check(sha(base64.b64decode(part.split(',')[1],validate=True))==read(root/'qkv-site.json')['image']['encoded_sha256'],'IMAGE')
        else:
            ids=sorted(map(int,read(kit/'increment/manifest18.json')))
            for f in src.namelist():
                sub,n=f.split('/')
                if n in info['files'] and (sub=='increment' or n not in ('run17.py','site17.py')):
                    check(sha(src.read(f))==info['files'][n]==inputs[n],'DS_CODE:'+n)
        data=export(m,root,kit,rev,flat=True)
        check(sorted(map(int,data['rows']))==sorted(ids),'ROW_SET')
        tmp=dest/(rev+'-facts.txt')
        binary=package(data)
        if tmp.exists() and tmp.read_bytes()!=binary:
            tmp=dest/(rev+'-facts-'+sha(binary)[:16]+'.txt')
        if tmp.exists():check(tmp.read_bytes()==binary,'PREVIOUS_FACTS_DIFFER')
        else:tmp.write_bytes(binary)
        report=record(z,tmp,dest/'ledger',blue=True)
    report.update(archive_sha256=sha((root/'SHA256SUMS.json').read_bytes()),
                  archived_file_count=len(original),elapsed_seconds=round(state['elapsed'],2),closed=True,
                  input_sha256=sha((O/(name+'-input.json')).read_bytes()),profile=info.get('profile','micro41'))
    for k,v in report['rows'].items():
        if not v['observed']:print(k,v.get('diagnostic'))
        else:print(k,v['route'],v['phases']['inject']['counts'],v['phases']['inject']['restored_tokens'])
    check(report['observed']==sorted(ids),'REVIEW_INCOMPLETE')
    path=O/'review18'/(rev+'-review.json')
    path.write_bytes(pack(report))
    print(name,len(report['observed']),report['elapsed_seconds'],report['archive_sha256'])

if __name__=='__main__':
    for v in sys.argv[1:]:live(v)
