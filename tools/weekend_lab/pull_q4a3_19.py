"""Single verified ARM64 Qwen4 A3 image. No device or Docker configuration changes."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import platform
import shutil
import subprocess as sp
import sys
import time
import urllib.request

GIB=1024**3
A2='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
A3='sha256:c2e4c4ea65808d9eca20df82660abedc4256c75f794a438ce92eb91f6dc09f49'
ARM='sha256:dfbfd027e5f8280efee444e06d92f1ecc20c4ab0532413801dbb7f2d4f637393'
root=Path(__file__).resolve().parent

def check(value,msg):
    if not value:raise RuntimeError(msg)

def info(*args):
    return sp.check_output(['docker',*args],timeout=30).decode().strip()

def utc():
    return datetime.now(timezone.utc).isoformat()

def main(reg):
    check(reg in ['quay.nju.edu.cn','quay.io'],'REGISTRY')
    meta=json.loads((root/'identity.json').read_bytes())
    check(platform.machine()=='aarch64' and meta['config_id']==A3 and meta['arm64_manifest_digest']==ARM,'PLATFORM')
    home=Path(info('info','--format','{{.DockerRootDir}}'))
    check(home==Path('/home/docker-system'),'DOCKER_ROOT')
    check(not any(n.startswith('dcat-') for n in info('ps','--format','{{.Names}}').splitlines()),'WINDOW_BUSY')
    req=urllib.request.Request('https://'+reg+'/v2/ascend/vllm-ascend/manifests/'+ARM,
        headers={'Accept':'application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json'})
    raw=urllib.request.urlopen(req,timeout=60).read()
    check('sha256:'+hashlib.sha256(raw).hexdigest()==ARM,'DIGEST')
    manifest=json.loads(raw)
    n=sum(i['size'] for i in manifest['layers'])
    check(n==meta['compressed_layer_bytes'] and manifest['config']['digest']==A3,'SIZE')
    twin=int(info('image','inspect','--format','{{.Size}}',A2))
    budget=max(4*n,twin*5//4+n+GIB//2)
    start=shutil.disk_usage(home).free
    check(start>=budget+15*GIB,'RESERVE')
    before=info('image','ls','--quiet','--no-trunc').splitlines()
    check(A3 not in before,'ALREADY_PRESENT')
    ref=reg+'/ascend/vllm-ascend@'+ARM
    state=dict(status='PULLING',ref=ref,started_at=utc(),reference_a2_size=twin,compressed_bytes=n,
               budget_bytes=budget,reserved_bytes=15*GIB,free_before=start,devices_used=False,removed=False)
    def save():
        state.update(updated_at=utc(),free_now=shutil.disk_usage(home).free)
        (root/'new.json').write_text(json.dumps(state,indent=2)+'\n')
        (root/'new.json').replace(root/'pull.json')
    check(not (root/'pull.json').exists(),'NEW_ATTEMPT_REQUIRED')
    save()
    with (root/'docker.log').open('xb') as stream:
        child=sp.Popen(['docker','pull',ref],stdout=stream,stderr=stream)
        begin=time.monotonic()
        while child.poll() is None:
            if shutil.disk_usage(home).free<16*GIB or time.monotonic()-begin>7200:
                child.terminate()
                state['status']='INTERRUPTED'
                save()
                return
            save()
            time.sleep(5)
        state['returncode']=child.returncode
        if child.returncode:
            state['status']='FAILED'
            save()
            return
    image,=json.loads(info('image','inspect',ref))
    check(image['Id']==A3 and image['Architecture']=='arm64' and image['RootFS']['Layers']==meta['rootfs_diff_ids'],'IMAGE')
    state.update(status='VERIFIED',identity={k:image.get(k) for k in ['Id','Size','Architecture','RepoDigests','Os']})
    save()

if __name__=='__main__':main(sys.argv[1])
