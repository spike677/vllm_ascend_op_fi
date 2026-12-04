"""Prepare a wheel-only B.2 candidate with separate test authority/trigger files."""
import argparse,hashlib,io,json,sys,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def prepare(candidate,optional,install,cpu,output):
    candidate,optional,install,cpu,output=map(Path,(candidate,optional,install,cpu,output))
    sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'experiments/q38_a2_full_20261201')]
    from freeze_candidate import build
    native=ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/native'
    proof=build(ROOT,candidate,install,native,cpu)
    proof['runtime_sha256']=json.loads(install.read_bytes())['runtime_sha256']
    name='external.row14_int8_token_post'
    job=dict(kind='b2row14',profile='text_1024_tokens4',mechanisms=[name],demos=[dict(row=14,mechanism=name)],
        source_commit=proof['source_commit'],implementation_sha256=proof['implementation_sha256'],runtime_sha256=proof['runtime_sha256'])
    document=dict(implementation_sha256=proof['implementation_sha256'],records=[],
        native_sha256={role:hashlib.sha256((native/file).read_bytes()).hexdigest() for role,file in
                      dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items()},
        qualification_granted=False,purpose='ACCEPTANCE_ONLY_NO_REGISTRATION_INSTALLED')
    files={}
    def js(name,value):files[name]=(json.dumps(value,indent=2)+'\n').encode()
    js('job.json',job);js('provenance.json',proof);js('formal-registry.json',document)
    for p in (candidate/'wheels').glob('*.whl'):files['wheels/'+p.name]=p.read_bytes()
    files['wheels/'+optional.name]=optional.read_bytes()
    for p in native.iterdir():
        if p.is_file():files['native/'+p.name]=p.read_bytes()
    files['validation/b2_fixture.py']=Path(__file__).with_name('b2_fixture.py').read_bytes()
    # Worker-extension imports do not run in EngineCore. Reuse the existing
    # opt-in general plugin so actual scheduler page notices reach both ranks.
    metadata='validation/dcat_page_probe-0.0.0.dist-info/'
    files[metadata+'METADATA']=b'Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n'
    files[metadata+'entry_points.txt']=b'[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n'
    files['validation/forced_model_failure.py']=(ROOT/'experiments/q38_a2_full_20261201/forced_model_failure.py').read_bytes()
    files['demo.py']=Path(__file__).with_name('row14_window_test.py').read_bytes()
    files['control_observation.py']=Path(__file__).with_name('control_observation.py').read_bytes()
    controller=(ROOT/'tools/b1_r4/window.py').read_text()
    def replace(old,new):
        nonlocal controller
        assert old in controller,old
        controller=controller.replace(old,new)
    replace('<15*1024**3','<10*1024**3');replace('HOME_FREE_BELOW_15_GIB','HOME_FREE_BELOW_10_GIB')
    replace('demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension','b2_fixture.B2FixtureExtension')
    replace('export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}', 'export PYTHONPATH=/opt/dcat-r2:/release/validation:${PYTHONPATH:-}')
    replace("DCAT_DEPLOYMENT_POLICY='/startup-policy.json',DCAT_DEPLOYMENT_POLICY_SHA256=policy_sha,",'')
    replace("config=dict(mechanisms=job['mechanisms']", "config=dict(mode='PRODUCT_ACCEPTANCE_ONLY',mechanisms=job['mechanisms']")
    replace("'--unix-socket','/run/dcatpfi/current/inference.sock',",'')
    replace("'http://localhost/v1/completions'","'http://127.0.0.1:18947/v1/completions'")
    files['window.py']=controller.encode()
    monitor=(ROOT/'experiments/historical_three_qwen38_20261130/exclusive_window.py').read_text()
    monitor=monitor.replace("c['Config'].get('Labels',{}).get", "(c['Config'].get('Labels') or {}).get").replace("=='historical-three'", "in ('historical-three','q38-full')")
    files['exclusive_window.py']=monitor.encode()
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()}
    js('manifest.json',manifest)
    output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for name,raw in files.items():
            item=tarfile.TarInfo(name);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
    result=dict(status='PREPARED_NOT_RUN',kind='b2row14',source_commit=proof['source_commit'],
        implementation_sha256=proof['implementation_sha256'],runtime_sha256=proof['runtime_sha256'],
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),
        max_window_seconds=6900,home_min_gib=10,qualification_granted=False)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'provenance.json').write_bytes(files['provenance.json'])
    return result

def launch(output):
    # Reuse the audited extraction/launch path, preserving its ownership rules.
    import types
    path=ROOT/'tools/b1_r4/prepare_window.py'
    source=path.read_text().replace('>=15*1024**3','>=10*1024**3').replace('HOME_FREE_BELOW_15_GIB','HOME_FREE_BELOW_10_GIB')
    module=types.ModuleType('b2_bounded_launch');module.__file__=str(path)
    exec(compile(source,str(path),'exec'),module.__dict__)
    return module.launch(output)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--launch',action='store_true')
    for name in ('candidate','optional','install','cpu'):p.add_argument('--'+name)
    a=vars(p.parse_args());go=a.pop('launch')
    print(json.dumps(launch(a['output']) if go else prepare(**a)))
