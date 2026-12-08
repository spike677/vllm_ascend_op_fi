"""Download only manifest-pinned model files; no repository code is executed."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.parse
import urllib.request


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    manifest=Path(sys.argv[1]); root=Path(sys.argv[2]).resolve()
    assert str(root).startswith('/home/dcat-q38-full-20261201/')
    root.mkdir(parents=True,exist_ok=True)
    m=json.loads(manifest.read_bytes()); rows=m['files']; state={'status':'DOWNLOADING','manifest_sha256':sha(manifest),'completed':[],'started_at':time.time()}
    statepath=root.parent/'download-state.json'
    def save():
        state['updated_at']=time.time(); tmp=statepath.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(statepath)
    remaining=sum(r['bytes'] for r in rows if not (root/r['path']).exists())
    assert shutil.disk_usage(root).free >= max(80*1024**3,remaining+10*1024**3), 'INITIAL_SPACE_GATE'
    save()
    try:
        for r in rows:
            p=(root/r['path']).resolve(); assert root in p.parents and not p.is_symlink()
            p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():
                assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'], 'EXISTING_FILE_MISMATCH:'+r['path']
            else:
                partial=p.with_name(p.name+'.part')
                url='https://modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8/resolve/'+urllib.parse.quote(r['revision'],safe='')+'/'+urllib.parse.quote(r['path'],safe='/')
                for attempt in range(3):
                    try:
                        offset=partial.stat().st_size if partial.exists() else 0
                        assert offset<=r['bytes']
                        if offset<r['bytes']:
                            request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
                            with urllib.request.urlopen(request,timeout=60) as response:
                                if offset and response.status!=206: raise RuntimeError('RESUME_NOT_SUPPORTED')
                                if offset: assert response.headers.get('Content-Range','').startswith(f'bytes {offset}-')
                                with partial.open('ab' if offset else 'wb') as f:
                                    last=0
                                    while True:
                                        b=response.read(4*1024*1024)
                                        if not b: break
                                        assert shutil.disk_usage(root).free-len(b)>=10*1024**3,'RESERVE_SPACE_GATE'
                                        f.write(b); offset+=len(b)
                                        assert offset<=r['bytes'],'OVERSIZE'
                                        if time.time()-last>15:
                                            state.update(current=r['path'],current_bytes=offset,current_total=r['bytes']);save();last=time.time()
                        assert partial.stat().st_size==r['bytes'],'SHORT_DOWNLOAD'
                        assert sha(partial)==r['sha256'],'SHA256_MISMATCH'
                        partial.replace(p);break
                    except Exception:
                        if attempt==2: raise
                        time.sleep(5)
            state['completed'].append({'path':r['path'],'bytes':r['bytes'],'sha256':r['sha256']});save()
            print(json.dumps({'verified':r['path'],'count':len(state['completed'])}),flush=True)
        state.update(status='SHA_VERIFIED_COMPLETE',elapsed_seconds=time.time()-state['started_at']);save()
    except Exception as e:
        state.update(status='FAILED',reason=type(e).__name__+':'+str(e));save();raise


if __name__=='__main__': main()
