"""Restore only the previously measured ARM64 A3 manifest during an idle interval."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess as sp
import time
import urllib.request

ROOT = Path('/home/dcat-q38-full-20261201/weekend-20261211')
OLD = ROOT / 'image-v41-1212'
REPO = 'quay.nju.edu.cn/ascend/vllm-ascend'
DIGEST = 'sha256:ceeb43a7cc175e24e30d3c74e269b85e7efaf68b1ee55e5661db6e3e7d025517'
CONFIG = 'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c'
GIB = 2**30
REF = REPO+'@'+DIGEST


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verified_budget(metadata, previous, image, raw):
    require('sha256:'+hashlib.sha256(raw).hexdigest()==DIGEST, 'MANIFEST')
    manifest=json.loads(raw)
    require(metadata['image']=='quay.io/ascend/vllm-ascend:v0.32.0rc1-a3'
            and metadata['arm64_manifest_digest']==DIGEST
            and metadata['config_id']==manifest['config']['digest']==CONFIG
            and previous['status']=='PULLED_VERIFIED' and previous['expected_id']==image['Id']==CONFIG
            and previous['image']==REF and REF in image['RepoDigests']
            and image['Architecture']=='arm64', 'IDENTITY')
    compressed=sum(layer['size'] for layer in manifest['layers'])
    unpacked=image['Size']
    require(compressed==metadata['compressed_layer_bytes']==9530471410 and
            len(manifest['layers'])==metadata['layer_count']==18 and
            previous['actual_unpacked_size']==unpacked==25655239450, 'SIZE')
    # One expanded copy plus twice the entire download and 25% layer/metadata overhead.
    return (unpacked*5+3)//4 + 2*compressed


def available():
    return shutil.disk_usage('/home').free


def ensure_idle():
    require(not any(n.startswith('dcat-') for n in sp.check_output(
        ['docker','ps','--format','{{.Names}}']).decode().splitlines()), 'ACTIVE_WINDOW')
    require(not sp.check_output(['docker','ps','-q','--filter','label=owner=demoncat']).strip(),'ACTIVE_SERVICE')
    require(not any('guard_service20.py' in s or ('docker pull' in s and DIGEST in s)
                    for s in sp.check_output(['ps','-eo','args']).decode().splitlines()), 'ACTIVE_CONTROLLER')


def run():
    require(platform.machine() in ('aarch64','arm64'),'ARM64')
    ensure_idle()
    read=lambda k:json.loads((OLD/k).read_bytes())
    req=urllib.request.Request('https://quay.nju.edu.cn/v2/ascend/vllm-ascend/manifests/'+DIGEST,
                              headers={'Accept':'application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json'})
    with urllib.request.urlopen(req,timeout=35) as response:
        raw=response.read(1024**2)
    metadata=read('metadata.json')
    budget=verified_budget(metadata,read('state.json'),read('image-identity.json'),raw)
    found=sp.run(['docker','image','inspect',CONFIG],capture_output=True)
    if found.returncode==0:
        require(json.loads(found.stdout)[0]['Id']==CONFIG,'CHANGED')
        print('ALREADY_PRESENT', CONFIG)
        return
    require(b'No such image' in found.stderr,'INSPECT_FAILED')
    ensure_idle()
    free=available()
    require(free>=budget+15*GIB,'SPACE')
    folder=ROOT/('restore-v41-'+time.strftime('%Y%m%d-%H%M%S'))
    folder.mkdir(mode=0o700)
    (folder/'manifest.json').write_bytes(raw)
    state=dict(image=REF,config=CONFIG,free_before=free,working_bytes=budget,reserved=15*GIB,
               archive=str(folder),deleted=False,devices=False,status='PULLING')
    def save():
        state['free_now']=available()
        tmp=folder/'state.tmp'
        tmp.write_text(json.dumps(state,sort_keys=True)+'\n')
        tmp.replace(folder/'state.json')
    save()
    print(json.dumps(state),flush=True)
    with (folder/'pull.log').open('xb') as log:
        start=time.monotonic()
        child=sp.Popen(['docker','pull',REF],stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        state['pid']=child.pid
        while child.poll() is None:
            state['elapsed']=time.monotonic()-start
            save()
            if state['free_now']<15*GIB or state['elapsed']>=7200:
                state['status']='STOPPED_CAPACITY_OR_BUDGET'
                child.terminate()
                child.wait(timeout=30)
                break
            time.sleep(5)
        state['returncode']=child.returncode
    if child.returncode or state['status']!='PULLING':
        if state['status']=='PULLING':
            state['status']='FAILED'
        save()
        raise RuntimeError('IMAGE_RESTORE_FAILED')
    state['status']='CHECKING'
    save()
    current=json.loads(sp.check_output(['docker','image','inspect',REF]))[0]
    require(current['Id']==CONFIG and current['Architecture']=='arm64' and REF in current['RepoDigests']
            and current['RootFS']['Layers']==metadata['rootfs_diff_ids']
            and current['Size']==25655239450,'IMAGE_DRIFT')
    state.update(status='VERIFIED',size=current['Size'],layers=len(current['RootFS']['Layers']))
    save()
    print(json.dumps(state))


if __name__=='__main__':
    run()
