"""Continue the pinned Q4 A3 range job only after its original writer exits.

Lightweight transfer and checksum are resumable. An explicit second invocation
in a gap is required to assemble the Docker archive. No devices are opened.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from q4_ranged19 import ARM, BASE, CHUNK, G, IDX, M, OUT, TAG, check, status, verify_file
from q4_parts20 import available

RATE = 6*M
RESERVE = 15*G


def room(size, home, tmp):
    return home >= 4*size+RESERVE and tmp >= 2*size+RESERVE


def free(size):
    return room(size, shutil.disk_usage('/home').free, shutil.disk_usage('/tmp').free)


def pressure():
    ticks = [int(s) for s in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
    return ticks[4],sum(ticks)


class Pace:
    def __init__(self, size):
        self.size=size
        self.lock=threading.Lock()
        self.last=pressure()
        self.next_check=self.cursor=time.monotonic()
        self.waits=0
        self.reason=None

    def reserve(self,n,rate=RATE):
        with self.lock:
            while True:
                now=time.monotonic()
                if now>=self.next_check:
                    a,b=pressure()
                    old,total=self.last
                    lag=(a-old)/max(b-total,1)
                    self.waits=max(0,min(4,self.waits+(1 if lag>.2 else -1)))
                    self.last=(a,b)
                    self.next_check=now+4
                reason=('space' if not free(self.size) else 'io_wait' if self.waits>=3 else
                        'operator' if (BASE/'hold-ranges').exists() else 'running')
                if self.reason!=reason:
                    self.reason=reason
                    print('PACE',time.time(),reason,flush=True)
                if reason=='running':break
                time.sleep(2)
            self.cursor=max(self.cursor,now)+n/rate
            time.sleep(max(0,self.cursor-time.monotonic()))


def expected(layers):
    return {(e['digest'][7:],off):min(e['size']-off,CHUNK)
            for e in layers for off in range(0,e['size'],CHUNK)}


def key(name,off):
    return name+'/'+str(off)


def validate(state):
    verify_file(BASE/'index.json',IDX)
    verify_file(BASE/'manifest.json',ARM)
    item,=[a for a in json.loads((BASE/'index.json').read_bytes())['manifests']
           if a['platform'].get('architecture')=='arm64' and a['platform'].get('os')=='linux']
    m=json.loads((BASE/'manifest.json').read_bytes())
    verify_file(BASE/'config.json',m['config']['digest'])
    entries=m['layers']
    check(item['digest']==ARM==state['manifest'] and state['index']==IDX and
          state['config']==m['config']['digest'] and state['tag']==TAG and
          state['size']==sum(e['size'] for e in entries) and state['parts']==len(expected(entries))
          and len(entries)==17 and not state['devices_used'],'IDENTITY')
    check(OUT.is_dir() and OUT.resolve()==OUT and str(OUT)==state['archive_path'] and
          not (OUT/'q4a3.tar').exists(),'OUT')
    for e in entries:
        p=OUT/e['digest'][7:]
        check(p.is_file() and not p.is_symlink() and p.stat().st_nlink==1 and
              p.stat().st_size==e['size'],'SIZE_OR_TYPE')
    return entries


def scan(entries,old,pace,complete=False):
    result={}
    for e in entries:
        name=e['digest'][7:]
        path=OUT/name
        digest=hashlib.sha256()
        count=0
        with path.open('rb') as f:
            for start,end in available(path,e['size']):
                pace.reserve(end-start,32*M)
                f.seek(start)
                raw=f.read(end-start)
                check(len(raw)==end-start,'SHORT')
                h=hashlib.sha256(raw).hexdigest()
                k=key(name,start)
                check(old.get(k,h)==h,'CHANGED_RANGE')
                result[k]=h
                digest.update(raw)
                count+=len(raw)
        if count==e['size']:
            check('sha256:'+digest.hexdigest()==e['digest'],'LAYER')
        else:
            check(not complete,'MISSING')
    check(old.keys()<=result.keys(),'MISSING_RANGE')
    return result


def save(state,entries,records,phase):
    total=sum(n for (a,b),n in expected(entries).items() if key(a,b) in records)
    data=dict(manifest=ARM,hashes=records,range_count=len(records),allocated_payload=total,
              ts=time.time(),writer_finished=len(records))
    nxt=BASE/'resume-ranges.next'
    with nxt.open('w') as out:
        json.dump(data,out,sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    nxt.replace(BASE/'ranges.json')
    state.update(bytes=total,finished=len(records))
    status(state,phase)


def fetch(name,off,n,total,pace):
    end=off+n-1
    for attempt in range(5):
        host='quay.io' if attempt in (2,4) else 'quay.nju.edu.cn'
        try:
            req=urllib.request.Request('https://'+host+'/v2/ascend/vllm-ascend/blobs/sha256:'+name,
                headers={'Range':f'bytes={off}-{end}','Accept-Encoding':'identity'})
            parts=bytearray()
            with urllib.request.urlopen(req,timeout=75) as r:
                check((r.status==206 and r.headers.get('Content-Range')==f'bytes {off}-{end}/{total}')
                      or (r.status==200 and off==0 and n==total),'RANGE')
                while len(parts)<n:
                    want=min(n-len(parts),256*1024)
                    pace.reserve(want)
                    data=r.read(want)
                    check(len(data)==want,'SHORT')
                    parts.extend(data)
                check(not r.read(1),'LONG')
        except (OSError,RuntimeError) as e:
            print('retry',name[:12],off,type(e).__name__,flush=True)
            time.sleep(2+attempt*2)
            continue
        pace.reserve(0)
        with (OUT/name).open('r+b') as f:
            f.seek(off)
            check(f.write(parts)==n,'WRITE')
            f.flush()
            os.fsync(f.fileno())
        return key(name,off),hashlib.sha256(parts).hexdigest()
    raise RuntimeError('UNREAD_RANGE '+key(name,off))


def resume(state,entries,pace):
    prior=BASE/'ranges.json'
    data=json.loads(prior.read_bytes())
    check(data['manifest']==ARM and data['range_count']==len(data['hashes']),'PRIOR')
    records=scan(entries,data['hashes'],pace)
    save(state,entries,records,'DOWNLOADING')
    sizes={e['digest'][7:]:e['size'] for e in entries}
    items=[(a,b,n) for (a,b),n in expected(entries).items() if key(a,b) not in records]
    errors=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(fetch,a,b,n,sizes[a],pace) for a,b,n in items]
        for future in as_completed(futures):
            try:
                k,h=future.result()
            except Exception as exc:
                errors.append(str(exc)[:100])
                continue
            records[k]=h
            save(state,entries,records,'DOWNLOADING')
    if errors:
        state['resume_errors']=errors
        status(state,'INCOMPLETE')
        raise RuntimeError(errors[0])
    check(state['bytes']==state['size'] and state['finished']==state['parts'],'TOTAL')
    status(state,'VERIFY')
    scan(entries,records,pace,True)
    state.update(verified_layers=len(entries))
    status(state,'LAYERS_VERIFIED')


def gap(size):
    check(free(size) and not (BASE/'hold-ranges').exists(),'SPACE_OR_HOLD')
    names=subprocess.check_output(['docker','ps','--format','{{.Names}}']).decode().splitlines()
    check(not any(v.startswith('dcat-') for v in names),'WINDOW')


def assemble(state,entries):
    check(state['status']=='LAYERS_VERIFIED' and state['verified_layers']==len(entries),'NOT_READY')
    gap(state['size'])
    cfg=state['config'][7:]+'.json'
    layers=[e['digest'][7:]+'/layer.tar' for e in entries]
    pending=OUT/'q4a3.tar.pending'
    with tarfile.open(pending,'x',format=tarfile.PAX_FORMAT) as tar:
        tar.add(BASE/'config.json',arcname=cfg)
        raw=json.dumps([dict(Config=cfg,RepoTags=[TAG],Layers=layers)]).encode()
        item=tarfile.TarInfo('manifest.json')
        item.size=len(raw)
        tar.addfile(item,io.BytesIO(raw))
        for e,name in zip(entries,layers):
            gap(state['size'])
            verify_file(OUT/e['digest'][7:],e['digest'])
            tar.add(OUT/e['digest'][7:],arcname=name)
    pending.rename(OUT/'q4a3.tar')
    status(state,'READY_TO_LOAD')


def main(action):
    import fcntl
    with (BASE/'pace.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:cmd=p.read_bytes().split(bytes(1))
            except OSError:continue
            check(os.fsencode(BASE/'q4_ranged19.py') not in cmd,'ORIGINAL_WRITER')
        state=json.loads((BASE/'progress.json').read_bytes())
        entries=validate(state)
        os.nice(15)
        subprocess.run(['ionice','-c','3','-p',str(os.getpid())],check=True)
        if action=='resume':
            check(state['status'] in ('DOWNLOADING','FAILED','INCOMPLETE','VERIFY'),'NOT_INTERRUPTED')
            resume(state,entries,Pace(state['size']))
        elif action=='assemble':
            assemble(state,entries)
        else:
            raise ValueError('ACTION')
        print(state['status'],state['finished'],flush=True)


if __name__=='__main__':main(sys.argv[1])
