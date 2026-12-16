"""Restore only the previously measured ARM64 A3 manifest during an idle interval."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess as sp
import time
import urllib.request
import urllib.parse

ROOT = Path('/home/dcat-q38-full-20261201/weekend-20261211')
OLD = ROOT / 'image-v41-1212'
REPO = 'quay.nju.edu.cn/ascend/vllm-ascend'
DIGEST = 'sha256:ceeb43a7cc175e24e30d3c74e269b85e7efaf68b1ee55e5661db6e3e7d025517'
CONFIG = 'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c'
GIB = 2**30
HISTORICAL_REF = REPO+'@'+DIGEST
REGISTRY = 'swr.cn-south-1.myhuaweicloud.com'
PROJECT = 'gpustack/vllm-ascend'
SWR = REGISTRY+'/'+PROJECT+'@'+DIGEST
INDEX = 'sha256:0ab8c92a89d36bbf33eb7bbf3d5bbfe661f520e8fcecaf3823e80b48d3a80afc'
TAG = 'v0.32.0rc1-a3'
MIME = ('application/vnd.docker.distribution.manifest.list.v2+json, '
        'application/vnd.oci.image.index.v1+json, '
        'application/vnd.docker.distribution.manifest.v2+json, '
        'application/vnd.oci.image.manifest.v1+json')


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(newurl.startswith('https://'),'SWR_REDIRECT')
        result=super().redirect_request(req,fp,code,msg,headers,newurl)
        if result is not None:
            result.remove_header('Authorization')
        return result


def exact(data,digest):
    require('sha256:'+hashlib.sha256(data).hexdigest()==digest,'SWR_DIGEST')
    return json.loads(data)


def read_swr():
    origin='https://'+REGISTRY
    client=urllib.request.build_opener(SecureRedirect())
    def get(path,token=None):
        req=urllib.request.Request(origin+path,headers={'Accept':MIME if '/manifests/' in path else '*/*'})
        if token:
            req.add_unredirected_header('Authorization','Bearer '+token)
        with client.open(req,timeout=30) as response:
            data=response.read(4*1024**2)
            require(response.status==200 and len(data)<4*1024**2,'SWR_METADATA')
            return data
    scope=urllib.parse.urlencode(dict(service='dockyard',scope='repository:'+PROJECT+':pull'))
    auth=json.loads(get('/swr/auth/v2/registry/auth/?'+scope))
    token=auth.get('token') or auth.get('access_token')
    require(isinstance(token,str) and token,'SWR_ANONYMOUS')
    base='/v2/'+PROJECT+'/'
    return (get(base+'manifests/'+TAG,token),get(base+'manifests/'+DIGEST,token),
            get(base+'blobs/'+CONFIG,token))


def verify_swr(descriptors, metadata):
    index,manifest,config=(exact(raw,h) for raw,h in zip(descriptors,[INDEX,DIGEST,CONFIG]))
    targets=[x['digest'] for x in index['manifests']
             if x['platform']['architecture']=='arm64' and x['platform']['os']=='linux']
    require(targets==[DIGEST] and manifest['config']['digest']==CONFIG
            and manifest['config']['size']==len(descriptors[2]),'SWR_PLATFORM')
    layers=manifest['layers']
    require(len(layers)==len({x['digest'] for x in layers})==18 and
            sum(l['size'] for l in layers)==9530471410,'SWR_LAYER_SET')
    require((config['os'],config['architecture'])==('linux','arm64') and
            len(config['rootfs']['diff_ids'])==18 and config['rootfs']['type']=='layers'
            and config['rootfs']['diff_ids']==metadata['rootfs_diff_ids'],'SWR_ROOTFS')
    return dict(source=SWR,history=HISTORICAL_REF,index=INDEX,manifest=DIGEST,config=CONFIG,
                platform='linux/arm64',layers=layers,diff_ids=config['rootfs']['diff_ids'])


def imported(image,proof):
    require(image['Id']==CONFIG and image['Architecture']=='arm64' and image['Os']=='linux'
            and SWR in (image['RepoDigests'] or []) and proof['source']==SWR
            and image['RootFS']['Layers']==proof['diff_ids'] and len(proof['diff_ids'])==18
            and image['Size']==25655239450,'IMAGE_DRIFT')
    return {k:image[k] for k in ('RepoDigests','Id','Architecture','Os','RootFS','Size')}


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
            and previous['image']==HISTORICAL_REF and HISTORICAL_REF in image['RepoDigests']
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
    import fcntl
    ticket=(ROOT/'restore-v41-swr.lock').open('a')
    fcntl.flock(ticket.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    ensure_idle()
    read=lambda k:json.loads((OLD/k).read_bytes())
    metadata=read('metadata.json')
    descriptors=read_swr()
    proof=verify_swr(descriptors,metadata)
    raw=descriptors[1]
    budget=verified_budget(metadata,read('state.json'),read('image-identity.json'),raw)
    found=sp.run(['docker','image','inspect',CONFIG],capture_output=True)
    if found.returncode==0:
        current=json.loads(found.stdout)[0]
        require(any(r.endswith('@'+DIGEST) for r in current.get('RepoDigests') or [])
                and current['Id']==CONFIG and current['Os']=='linux'
                and current['Architecture']=='arm64' and current['RootFS']['Layers']==proof['diff_ids']
                and current['Size']==25655239450,'CHANGED')
        print('ALREADY_PRESENT', CONFIG,current['RepoDigests'])
        return
    require(b'No such image' in found.stderr,'INSPECT_FAILED')
    ensure_idle()
    free=available()
    require(free>=budget+15*GIB,'SPACE')
    folder=ROOT/('restore-v41-'+time.strftime('%Y%m%d-%H%M%S'))
    folder.mkdir(mode=0o700)
    for filename,raw in zip(('index','manifest','config'),descriptors):
        (folder/(filename+'.json')).write_bytes(raw)
    (folder/'source.json').write_text(json.dumps(proof,sort_keys=True)+'\n')
    (folder/'anonymous').mkdir(mode=0o700)
    state=dict(image=SWR,historical_ref=HISTORICAL_REF,manifest=DIGEST,config=CONFIG,free_before=free,working_bytes=budget,reserved=15*GIB,
               archive=str(folder),deleted=False,devices=False,status='PULLING')
    def save():
        state['free_now']=available()
        tmp=folder/'state.tmp'
        tmp.write_text(json.dumps(state,sort_keys=True)+'\n')
        tmp.replace(folder/'state.json')
    save()
    print(json.dumps(state),flush=True)
    ensure_idle()
    with (folder/'pull.log').open('xb') as log:
        start=time.monotonic()
        # This host runs an older daemon without the optional --platform
        # flag. The selected digest already is the exact ARM64 child manifest.
        child=sp.Popen(['docker','--config',str(folder/'anonymous'),'pull',SWR],stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL)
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
    current=json.loads(sp.check_output(['docker','image','inspect',SWR]))[0]
    identity=imported(current,proof)
    (folder/'installed.json').write_text(json.dumps(identity,sort_keys=True)+'\n')
    state.update(status='VERIFIED',size=current['Size'],layers=len(current['RootFS']['Layers']))
    save()
    print(json.dumps(state))


if __name__=='__main__':
    run()
