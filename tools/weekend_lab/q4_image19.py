"""Verify public Qwen4 image metadata by digest. No credentials or Docker changes."""
from pathlib import Path
import hashlib
import json
import urllib.request
import time

TAG = 'qwen4-35b-a3b-a3'
INDEX = 'sha256:fd7cf649218cb648b44723623e84264495744a0e076cc737c76e16b25e8a4f82'
ARM = 'sha256:dfbfd027e5f8280efee444e06d92f1ecc20c4ab0532413801dbb7f2d4f637393'
A2 = 'sha256:79911ba10303695677c1996ba67faddfb40383457fd47ac81fad61ae45c5e22e'
FOLDER=Path('.codex-tmp/framework-image-metadata')/(TAG+'-20261215')
HEADERS={'Accept':'application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json'}

def verify(value, reason):
    if not value:raise ValueError(reason)

def digest(b):
    return 'sha256:'+hashlib.sha256(b).hexdigest()

def fetch(path,key,pin):
    output=FOLDER/(key+'.json')
    if output.exists():
        b=output.read_bytes()
        verify(digest(b)==pin,'CACHE_DRIFT')
        return json.loads(b)
    for n in range(3):
        try:
            req=urllib.request.Request('https://quay.io/v2/ascend/vllm-ascend/'+path,headers=HEADERS)
            with urllib.request.urlopen(req,timeout=27) as r:
                data=r.read()
                verify(digest(data)==r.headers.get('Docker-Content-Digest',pin)==pin,'IDENTITY:'+digest(data))
            v=json.loads(data)
            output.write_bytes(data)
            print(key,pin,flush=True)
            return v
        except OSError:
            if n==2:raise
            time.sleep(2+n)

def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    idx=fetch('manifests/'+TAG,'index',INDEX)
    arm,=[a for a in idx['manifests'] if a['platform'].get('architecture')=='arm64' and a['platform'].get('os')=='linux']
    verify(arm['digest']==ARM,'PLATFORM')
    data=fetch('manifests/'+ARM,'manifest',ARM)
    cfg=data['config']['digest']
    config=fetch('blobs/'+cfg,'config',cfg)
    verify(config['architecture']=='arm64' and config['os']=='linux','NOT_ARM')
    old=fetch('manifests/'+A2,'a2',A2)
    verify(old['config']['digest']=='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7','A2')
    summary=dict(image='quay.io/ascend/vllm-ascend:'+TAG,index_digest=INDEX,arm64_manifest_digest=ARM,
        config_id=cfg,compressed_layer_bytes=sum(t['size'] for t in data['layers']),layer_count=len(data['layers']),
        rootfs_diff_ids=config['rootfs']['diff_ids'],a2_manifest=A2,a2_config=old['config']['digest'],
        a2_compressed=sum(t['size'] for t in old['layers']),
        different_layers=[n+1 for n,(a,b) in enumerate(zip(data['layers'],old['layers'])) if a['digest']!=b['digest']])
    (FOLDER/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in summary.items() if k!='rootfs_diff_ids'})

if __name__=='__main__':main()
