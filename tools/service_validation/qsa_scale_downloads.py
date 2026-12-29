"""Run with Python 3.10+ in the evidence directory. No accelerator, model or network."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok,item):
    if not ok:
        raise ValueError(item)


def verify(root):
    m=json.loads((root/'manifest.json').read_bytes())
    raw=(root/'source_mapping.json').read_bytes()
    require(sha(raw)==m['source_mapping_sha256'],'mapping')
    mapping=json.loads(raw)
    require([r['group'] for r in m['archives']]==['baseline','fault','restored'],'groups')
    index={}
    for row in m['archives']:
        group=row['group']
        p=root/'downloads'/(group+'.zip')
        require(p.relative_to(root).as_posix()==row['path'] and p.stat().st_size==row['bytes']
                and sha(p.read_bytes())==row['sha256'],row['path'])
        with ZipFile(p) as z:
            inv=json.loads(z.read('MANIFEST-'+group+'.json'))
            require(len(z.namelist())==len(inv)+1 and len(set(z.namelist()))==len(z.namelist()),'names')
            for name,meta in inv.items():
                b=z.read(name)
                require(meta==dict(bytes=len(b),sha256=sha(b)) and name not in index,name)
                prefix='data/cases/' if name.startswith('data/cases/'+group+'/') else 'data/common/'
                require(name.startswith(prefix) and (prefix!='data/common/' or group=='baseline'),name)
                path=(root/name.removeprefix(prefix)).resolve()
                require(path.is_relative_to(root) and path.read_bytes()==b and path.suffix!='.pt',name)
                index[name]=meta
    wanted=set()
    for i,group in enumerate(('baseline','fault','restored')):
        for rank in (0,1):
            wanted.add(f'{group}/config_rank{rank}.json')
            for step in range(i*8,i*8+8):
                for f in ('dump','stack','construct'):
                    wanted.add(f'{group}/observation/step{step}/rank{rank}/{f}.json')
    for record in mapping['files']:
        f=record['file']
        require(f in wanted and record['archive_member']=='data/cases/'+f and
                index['data/cases/'+f]==dict(bytes=record['bytes'],sha256=record['sha256']),f)
        wanted.remove(f)
    require(not wanted,'missing rank or step')
    result=json.loads((root/'inference_result.json').read_bytes())
    require(result['archive']==mapping['archive_sha256'] and result['raw_readers_verified'] and
            result['receipts']['clean']['recovery'] and result['release']['removed'],'evidence')
    checks=root/'SHA256SUMS'
    if checks.is_file():
        for line in checks.read_text().splitlines():
            h,k=line.split('  ',1)
            file=(root/k).resolve()
            require(file.is_relative_to(root) and sha(file.read_bytes())==h,k)
    return dict(verified=True,archives=3,rank_steps=48,trio_files=144,
                data_files=len(index),inference_qualification=False)


if __name__=='__main__':
    print(json.dumps(verify(Path(__file__).resolve().parent),indent=2))
