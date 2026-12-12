"""One pinned image pull during an idle device interval; never deletes data."""
import argparse
import datetime
import json
import pathlib
import platform
import shutil
import subprocess
import time

GIB=1024**3


def main():
    p=argparse.ArgumentParser();p.add_argument('metadata');p.add_argument('output');p.add_argument('--registry',choices=('quay.io','quay.nju.edu.cn'),default='quay.io');a=p.parse_args()
    m=json.loads(pathlib.Path(a.metadata).read_bytes());out=pathlib.Path(a.output)
    assert out.is_dir() and not (out/'state.json').exists()
    assert m['image'] in ('quay.io/ascend/vllm-ascend:v0.30.0-a3','quay.io/ascend/vllm-ascend:v0.30.0','quay.io/ascend/vllm-ascend:v0.32.0rc1','quay.io/ascend/vllm-ascend:v0.30.0.post2','quay.io/ascend/vllm-ascend:v0.30.0.post2-a3','quay.io/ascend/vllm-ascend:v0.32.0rc1-a3','quay.io/ascend/vllm-ascend:v0.30.0.post2-a5')
    assert m['arm64_manifest_digest'].startswith('sha256:') and len(m['arm64_manifest_digest'])==71
    assert platform.machine() in ('aarch64','arm64'),'ARM64_HOST_REQUIRED'
    budget=max(64*GIB,4*m['compressed_layer_bytes'])
    free=shutil.disk_usage('/home').free
    assert free>=budget+15*GIB,'IMAGE_BUDGET_PLUS_15_GIB_REQUIRED'
    running=subprocess.check_output(['docker','ps','--filter','label=owner=demoncat','--format','{{.Names}}']).decode().splitlines()
    assert not running,'ACTIVE_DEMONCAT_CONTAINER'
    named=subprocess.check_output(['docker','ps','--format','{{.Names}}']).decode().splitlines()
    assert not any(n.startswith('dcat-') for n in named),'ACTIVE_DEMONCAT_WINDOW'
    before=subprocess.check_output(['docker','image','ls','--no-trunc','--quiet']).decode().splitlines()
    (out/'before-image-ids.json').write_text(json.dumps(sorted(set(before)),indent=2)+'\n')
    ref=a.registry+'/ascend/vllm-ascend@'+m['arm64_manifest_digest']
    state=dict(status='PULLING',image=ref,expected_id=m['config_id'],free_before=free,
        conservative_unpack_budget=budget,reserved_bytes=15*GIB,deleted_anything=False,devices=[],
        started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def save():
        state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out/'state.json').write_text(json.dumps(state,indent=2)+'\n')
    save();start=time.monotonic()
    with (out/'pull.log').open('wb') as log:
        # The ARM64 child manifest is already pinned. Old Docker rejects
        # --platform unless experimental mode is enabled; do not change daemon.
        child=subprocess.Popen(['docker','pull',ref],stdout=log,stderr=subprocess.STDOUT)
        state['pid']=child.pid;save()
        while child.poll() is None:
            state['free_now']=shutil.disk_usage('/home').free
            state['elapsed_seconds']=time.monotonic()-start
            if state['free_now']<15*GIB or state['elapsed_seconds']>7200:
                state['status']='STOPPED_CAPACITY_OR_BUDGET';child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                state['returncode']=child.returncode;save();return
            save();time.sleep(5)
    state['returncode']=child.returncode
    if child.returncode:
        state['status']='FAILED';save();return
    actual=json.loads(subprocess.check_output(['docker','image','inspect',ref]))[0]
    assert actual['Id']==m['config_id'] and actual['Architecture']=='arm64'
    (out/'image-identity.json').write_text(json.dumps({k:actual[k] for k in ('Id','RepoDigests','Architecture','Size')},indent=2)+'\n')
    state.update(status='PULLED_VERIFIED',actual_unpacked_size=actual['Size'],new_image=actual['Id'] not in before,
        elapsed_seconds=time.monotonic()-start,free_after=shutil.disk_usage('/home').free)
    save()


if __name__=='__main__':main()
