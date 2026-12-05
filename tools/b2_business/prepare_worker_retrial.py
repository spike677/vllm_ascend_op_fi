"""Reissue exact 023cc5a3 product bytes; test-package fixes only."""
import hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def digest(b):return hashlib.sha256(b).hexdigest()
def prepare(output):
    original=ROOT/'.codex-tmp/b2/row14-window-3'
    proof=json.loads((original/'prepare.json').read_bytes())
    raw=(original/'input.tar.gz').read_bytes()
    assert digest(raw)==proof['archive_sha256']
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        files={m.name:tf.extractfile(m).read() for m in tf.getmembers()}
    before=dict(files);old_manifest=json.loads(files.pop('manifest.json'))
    for name,item in old_manifest.items():assert digest(files[name])==item['sha256'],name
    prefix='validation/dcat_page_probe-0.0.0.dist-info/'
    files[prefix+'METADATA']=b'Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n'
    files[prefix+'entry_points.txt']=b'[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n'
    files['control_observation.py']=Path(__file__).with_name('control_observation.py').read_bytes()
    code=files['demo.py'].decode()
    code=code.replace('from pathlib import Path','from pathlib import Path\nfrom control_observation import health')
    assert "ex.get('/health')" in code
    code=code.replace("ex.get('/health')", "original('forced-api-health',health('http://127.0.0.1:18947'))")
    code=code.replace("if i==0:fault=infer(f'cycle{cycle}-fault{i}',True)","if i==0:\n                    fault=infer(f'cycle{cycle}-fault{i}',True)\n                    if cycle==0:original('direct-while-enabled',dict(transport='DIRECT_VLLM_HTTP',endpoint='http://127.0.0.1:18947/v1/completions',active=active,http_original='cycle0-fault0-http.json',health=health('http://127.0.0.1:18947')))")
    files['demo.py']=code.encode()
    controller=files['window.py'].decode()
    controller=controller.replace("        for item in job['demos']:\n", "        for item in job['demos']:\n            if (root/'stop-items').exists():raise ValueError('EXECUTOR_STOP_AT_ITEM_BOUNDARY')\n")
    files['window.py']=controller.encode()
    unchanged={n:digest(b) for n,b in before.items() if n.startswith(('wheels/','native/')) or n in ('job.json','provenance.json','formal-registry.json','validation/b2_fixture.py','validation/forced_model_failure.py')}
    for n,sha in unchanged.items():assert digest(files[n])==sha,n
    changed=[n for n,b in files.items() if before.get(n)!=b]
    assert set(changed)=={prefix+'METADATA',prefix+'entry_points.txt','control_observation.py','demo.py','window.py'}
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    manifest={n:dict(bytes=len(b),sha256=digest(b)) for n,b in files.items()}
    files['manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for n,b in files.items():
            info=tarfile.TarInfo(n);info.size=len(b);tf.addfile(info,io.BytesIO(b))
    result=dict(proof,status='PREPARED_NOT_RUN',archive_sha256=digest((output/'input.tar.gz').read_bytes()),original_archive_sha256=proof['archive_sha256'],product_bytes_unchanged=unchanged,test_changes=changed)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
