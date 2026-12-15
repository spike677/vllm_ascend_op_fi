"""Acquire only the pinned Q4 A3 manifest with verified byte ranges into a task-local archive."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import io
import json
import os
import shutil
import subprocess as sp
import tarfile
import time
import urllib.request

BASE=Path(__file__).resolve().parent
OUT=Path('/tmp')/('dcat-q4-'+BASE.parent.name+'-'+BASE.name)
ARM='sha256:dfbfd027e5f8280efee444e06d92f1ecc20c4ab0532413801dbb7f2d4f637393'
IDX='sha256:fd7cf649218cb648b44723623e84264495744a0e076cc737c76e16b25e8a4f82'
TAG='dcat-audit-q4a3:dfbfd027e5f8-1215'
M=1024**2
G=1024**3
CHUNK=32*M

def check(v,msg):
    if not v:raise RuntimeError(msg)
def digest(b):return 'sha256:'+hashlib.sha256(b).hexdigest()
def verify_file(p,expected):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*M),b''):h.update(block)
    check('sha256:'+h.hexdigest()==expected,p.name)
def status(record, phase):
    record.update(status=phase,updated=datetime.now(timezone.utc).isoformat())
    tmp=BASE/'progress.next'
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(BASE/'progress.json')
def part(entry,offset):
    h=entry['digest']
    size=entry['size']
    end=min(size,offset+CHUNK)-1
    for attempt in range(5):
        host='quay.io' if attempt in (2,4) else 'quay.nju.edu.cn'
        try:
            req=urllib.request.Request('https://'+host+'/v2/ascend/vllm-ascend/blobs/'+h,
                headers={'Range':'bytes=%d-%d'%(offset,end),'Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=75) as r:
                check(r.status==206 and r.headers.get('Content-Range')=='bytes %d-%d/%d'%(offset,end,size)
                    or r.status==200 and offset==0 and end+1==size,'RANGE')
                data=r.read(end-offset+2)
                check(len(data)==end-offset+1,'LENGTH')
            with (OUT/h[7:]).open('r+b') as f:
                f.seek(offset)
                f.write(data)
            return len(data)
        except Exception as e:
            print(h[7:19],offset,host,type(e).__name__,getattr(e,'code',None),flush=True)
            time.sleep(2+attempt*2)
    raise RuntimeError('READ '+str(offset)+' '+h)

def main():
    state=dict(devices_used=False,manifest=ARM,index=IDX,tag=TAG,started=time.time(),bytes=0)
    status(state,'VALIDATE')
    try:
        verify_file(BASE/'index.json',IDX)
        arm,=[m for m in json.loads((BASE/'index.json').read_bytes())['manifests']
                  if m['platform'].get('architecture')=='arm64' and m['platform'].get('os')=='linux']
        check(arm['digest']==ARM,'ARM')
        verify_file(BASE/'manifest.json',ARM)
        manifest=json.loads((BASE/'manifest.json').read_bytes())
        blobs=manifest['layers']
        config=manifest['config']['digest']
        verify_file(BASE/'config.json',config)
        doc=json.loads((BASE/'config.json').read_bytes())
        check(doc['architecture']=='arm64' and doc['os']=='linux','PLATFORM')
        size=sum(e['size'] for e in blobs)
        state.update(size=size,config=config,archive_path=str(OUT))
        check(shutil.disk_usage('/tmp').free>=size*2+15*G,'TEMP_SPACE')
        check(shutil.disk_usage('/home').free>=4*size+15*G,'COLD_SPACE')
        check(int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines()
                       if l.startswith('MemAvailable:')))*1024>64*G,'MEMORY')
        check(not any(v.startswith('dcat-') for v in sp.check_output(['docker','ps','--format','{{.Names}}']).decode().splitlines()),'WINDOW')
        OUT.mkdir(mode=0o700)
        jobs=[]
        for entry in blobs:
            with (OUT/entry['digest'][7:]).open('xb') as f:f.truncate(entry['size'])
            jobs.extend((entry,i) for i in range(0,entry['size'],CHUNK))
        state.update(parts=len(jobs),finished=0)
        status(state,'DOWNLOADING')
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(part,a,b) for a,b in jobs]
            for fut in as_completed(futures):
                state['bytes']+=fut.result()
                state['finished']+=1
                status(state,'DOWNLOADING')
        status(state,'VERIFY')
        for e in blobs:verify_file(OUT/e['digest'][7:],e['digest'])
        check(state['bytes']==size,'TOTAL')
        state.update(verified_layers=len(blobs))
        layers=[e['digest'][7:]+'/layer.tar' for e in blobs]
        cfg=config[7:]+'.json'
        with tarfile.open(OUT/'q4a3.tar','x',format=tarfile.PAX_FORMAT) as tar:
            tar.add(BASE/'config.json',arcname=cfg)
            raw=json.dumps([dict(Config=cfg,RepoTags=[TAG],Layers=layers)]).encode()
            item=tarfile.TarInfo('manifest.json')
            item.size=len(raw)
            tar.addfile(item,io.BytesIO(raw))
            for e,name in zip(blobs,layers):tar.add(OUT/e['digest'][7:],arcname=name)
        status(state,'READY_TO_LOAD')
    except Exception as e:
        state['error']=str(e)[:195]
        status(state,'FAILED')
        raise

if __name__=='__main__':main()
