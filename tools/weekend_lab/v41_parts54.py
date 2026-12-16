"""Bounded cold store for the exact V4.1 A3 layers. No Docker or device operations."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

from v41_image_restore45 import CONFIG, DIGEST, GIB, require

INDEX='sha256:0ab8c92a89d36bbf33eb7bbf3d5bbfe661f520e8fcecaf3823e80b48d3a80afc'
STEP=16*1024**2
RATE=4*1024**2
RESERVE=15*GIB
META=Path('.codex-tmp/framework-image-metadata/v0.32.0rc1-a3-20261212')
STORE=Path('.codex-tmp/v41-rc1-a3-parts')
SIZE=9530471410


def sha(b):
    return 'sha256:'+hashlib.sha256(b).hexdigest()


def catalogue(folder):
    def read(name,h):
        b=(folder/(name+'.json')).read_bytes()
        require(sha(b)==h,'IDENTITY_'+name)
        return json.loads(b)
    index=read('index',INDEX)
    manifest=read('manifest',DIGEST)
    config=read('config',CONFIG)
    require([m['digest'] for m in index['manifests'] if m['platform']['os']=='linux' and
             m['platform']['architecture']=='arm64']==[DIGEST],'INDEX_ARM')
    require(manifest['config']['digest']==CONFIG and (config['os'],config['architecture'])==
            ('linux','arm64') and len(config['rootfs']['diff_ids'])==18,'CONFIG')
    layers=manifest['layers']
    require(len(layers)==len(set(z['digest'] for z in layers))==18 and
            sum(z['size'] for z in layers)==SIZE,'LAYER_COUNT')
    return layers


def parts(layer):
    for lo in range(0,layer['size'],STEP):
        hi=min(lo+STEP,layer['size'])
        yield (layer['digest'][7:]+'-%012d'%lo,lo,hi)


def receive(response,lo,hi,total):
    content=response.headers.get('Content-Range')
    require((response.status==206 and content=='bytes %d-%d/%d'%(lo,hi-1,total))
            or (response.status==200 and lo==0 and hi==total),'BAD_RANGE')
    require(response.headers.get('Content-Encoding','identity')=='identity','ENCODING')
    b=response.read(hi-lo+1)
    require(len(b)==hi-lo,'INCOMPLETE_RANGE')
    return b


def fetch(layer,lo,hi,deadline):
    failure=[]
    for host in ('quay.io','quay.nju.edu.cn','quay.io'):
        require(time.monotonic()<deadline,'DOWNLOAD_BUDGET')
        req=urllib.request.Request('https://'+host+'/v2/ascend/vllm-ascend/blobs/'+layer['digest'],
                headers={'Range':'bytes=%d-%d'%(lo,hi-1),'Accept-Encoding':'identity'})
        try:
            t=time.monotonic()
            with urllib.request.urlopen(req,timeout=55) as response:
                require(response.geturl().startswith('https://'),'REDIRECT')
                block=receive(response,lo,hi,layer['size'])
            # No concurrent transfers. Rate limit includes time spent reading.
            time.sleep(max(0,len(block)/RATE-(time.monotonic()-t)))
            return block
        except (OSError,ValueError,RuntimeError) as e:
            failure.append((host,type(e).__name__,getattr(e,'code',None)))
            time.sleep(2)
    raise RuntimeError('RANGE_TRANSPORT '+str((layer['digest'],lo,failure)))


def previous(root, name, record, n):
    file=root/name
    if name not in record:
        return None
    require(file.is_file() and not file.is_symlink() and file.stat().st_size==n,'PART_MISSING')
    data=file.read_bytes()
    require(sha(data)==record[name],'RECHECK_PART')
    return data


def acquire(root,layers,duration,stop,*,transfer=None):
    """Recheck each completed range. An interrupted unrecorded part is never trusted."""
    started=time.monotonic()
    ledger=root/'ranges.json'
    old=json.loads(ledger.read_bytes()) if ledger.is_file() else dict(manifest=DIGEST,parts={})
    require(old['manifest']==DIGEST,'RESUME_MANIFEST')
    saved=old['parts']
    expected={k:hi-lo for layer in layers for k,lo,hi in parts(layer)}
    require(saved.keys()<=expected.keys(),'FOREIGN_PART')
    status=dict(manifest=DIGEST,config=CONFIG,index=INDEX,phase='checking',
                parts=saved,total=len(expected),verified_layers=[],pid=os.getpid(),
                devices_used=False,qualification_granted=False)
    def record(phase):
        status.update(phase=phase,updated=time.time(),finished=len(saved),
                      bytes=sum(expected[k] for k in saved),free=shutil.disk_usage(root).free)
        tmp=root/'ranges.next'
        tmp.write_text(json.dumps(status,sort_keys=True)+'\n')
        tmp.replace(ledger)
    record('checking')
    try:
        for layer in layers:
            h=hashlib.sha256()
            for name,lo,hi in parts(layer):
                if stop.exists() or time.monotonic()-started>=duration:
                    status['reason']='MANUAL_PAUSE' if stop.exists() else 'DOWNLOAD_BUDGET'
                    record('paused')
                    return
                data=previous(root,name,saved,hi-lo)
                if data is None:
                    require(shutil.disk_usage(root).free>=RESERVE+2*SIZE-status['bytes'],'SPACE')
                    data=(transfer or fetch)(layer,lo,hi,started+duration)
                    require(len(data)==hi-lo,'INCOMPLETE_RANGE')
                    temporary=root/(name+'.part')
                    with temporary.open('wb') as w:
                        w.write(data)
                        w.flush()
                        os.fsync(w.fileno())
                    temporary.replace(root/name)
                    saved[name]=sha(data)
                    record('downloading')
                    if transfer is not None and hasattr(transfer,'saved'):
                        transfer.saved(name,ledger,hi-lo)
                h.update(data)
            require('sha256:'+h.hexdigest()==layer['digest'],'COMPRESSED_LAYER')
            status['verified_layers'].append(layer['digest'])
            record('verifying')
        record('verified')
    except Exception as e:
        status['error']=str(e)[:280] if isinstance(e,(ValueError,RuntimeError)) else type(e).__name__
        record('failed')
        raise

def original_stopped(root):
    proof=json.loads((root/'server-result.json').read_bytes())
    require(proof.get('status') in ('STOPPED_CAPACITY_OR_BUDGET','FAILED') and
            proof.get('pull_exited') is True and proof.get('present') is False and
            proof['manifest']==DIGEST and proof['config']==CONFIG,'ORIGINAL_STILL_ACTIVE')


def run():
    layers=catalogue(META)
    original_stopped(STORE)
    ticket=STORE/'active.pid'
    with ticket.open('x') as f:
        f.write(str(os.getpid()))
    try:
        acquire(STORE,layers,7200,STORE/'pause')
    finally:
        require(ticket.read_text()==str(os.getpid()),'OWNER_CHANGED')
        ticket.unlink()


if __name__=='__main__':
    run()
