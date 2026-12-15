"""Record local restart hashes for complete, stable ranges. The manifest identifies layers only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from q4_ranged19 import ARM,BASE,CHUNK,G,IDX,OUT,check,verify_file


def available(path,size):
    with path.open('rb') as f:
        for off in range(0,size,CHUNK):
            end=min(size,off+CHUNK)
            if os.lseek(f.fileno(),off,os.SEEK_HOLE)>=end:
                yield off,end


def snapshot():
    os.nice(15)
    subprocess.run(['ionice','-c','3','-p',str(os.getpid())],check=True)
    verify_file(BASE/'index.json',IDX)
    verify_file(BASE/'manifest.json',ARM)
    layers=json.loads((BASE/'manifest.json').read_bytes())['layers']
    size=sum(e['size'] for e in layers)
    prior=BASE/'ranges.json'
    records=json.loads(prior.read_bytes())['hashes'] if prior.exists() else {}
    full=[]
    used=0
    for entry in layers:
        path=OUT/entry['digest'][7:]
        check(path.is_file() and not path.is_symlink() and path.stat().st_size==entry['size'],'BLOB')
        total=0
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for start,end in available(path,entry['size']):
                # Stop at the original free-space threshold. Never fill sparse holes.
                import shutil
                check(shutil.disk_usage('/home').free>=4*size+15*G and
                      shutil.disk_usage('/tmp').free>=2*size+15*G,'SPACE')
                f.seek(start)
                raw=f.read(end-start)
                check(len(raw)==end-start,'SHORT')
                h=hashlib.sha256(raw).hexdigest()
                key=path.name+'/'+str(start)
                check(records.get(key,h)==h,'LOCAL_RANGE_CHANGED')
                records[key]=h
                total+=len(raw)
                digest.update(raw)
                time.sleep(len(raw)/(32*1024**2))
        used+=total
        if total==entry['size']:
            check('sha256:'+digest.hexdigest()==entry['digest'],'LAYER')
            full.append(entry['digest'])
    progress=json.loads((BASE/'progress.json').read_bytes())
    check(progress['manifest']==ARM and progress['size']==size and
          progress['index']==IDX and str(OUT)==progress['archive_path'],'DOWNLOAD_STATE')
    state=dict(manifest=ARM,hashes=records,layers_verified=full,range_count=len(records),
               allocated_payload=used,writer_finished=progress['finished'],ts=time.time())
    tmp=BASE/'ranges.next'
    with tmp.open('x') as f:
        json.dump(state,f,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(prior)
    print(len(records),used,len(full),progress['finished'])


if __name__=='__main__':
    snapshot()
