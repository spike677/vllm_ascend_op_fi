"""Prepare one installed-only B.1 window after independently verified P5-B."""
import argparse,base64,hashlib,io,json,subprocess,tarfile,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]

def prepare(*,primary,output):
    primary=Path(primary).resolve();output=Path(output)
    proof=json.loads((HERE/'b1-f3268027-provenance.json').read_bytes())
    from frozen_snapshot import build
    from installed_wheel_probe import candidate_files
    files,identities=build(REPO,HERE/'b1-f3268027-provenance.json',primary/'experiments/q38_a2_full_20261201/evidence/native-freeze-1796197060600190400')
    if identities['implementation_sha256']!=proof['implementation_sha256']:raise ValueError('B1_PRODUCT_CHANGED_AFTER_INSTALL_CHECK')
    files.update(candidate_files(REPO,HERE/'evidence/b1-f3268027-candidate',proof))
    files['release-provenance.json']=(HERE/'b1-f3268027-provenance.json').read_bytes()
    inputs={'b1/reference.json':primary/'experiments/q38_a2_full_20261201/evidence/R7-formal-registry-r2/formal-registry.json',
        'b1/inventory.json':HERE/'framework-source-inventory-b1-reference.json',
        'b1/impact-review.json':HERE/'b1-impact-review.json'}
    for name,path in inputs.items():files[name]=path.read_bytes()
    optional=HERE/'evidence/optional-effect-candidate-r4/wheels/dcatpfi_effect-0.1.0rc1-py3-none-any.whl'
    if hashlib.sha256(optional.read_bytes()).hexdigest()!='30cd4e01c014459148a3a15c3daa084e18a85008224357dea38dcc8eaebf55ca':raise ValueError('B1_OPTIONAL_WHEEL_CHANGED')
    files['optional-wheel/'+optional.name]=optional.read_bytes()
    for name in ('dcat','dcatpfi-registry','demo.sh'):
        files['tools/legacy-cfe-bin/'+name]=(REPO/'tools/legacy-cfe-bin'/name).read_bytes()
    for path in (REPO/'reference_host').rglob('*.py'):
        files[path.relative_to(REPO).as_posix()]=path.read_bytes()
    monitor=(REPO/'experiments/historical_three_qwen38_20261130/exclusive_window.py').read_text()
    monitor=monitor.replace("c['Config'].get('Labels',{}).get", "(c['Config'].get('Labels') or {}).get").replace("=='historical-three'", "in ('historical-three','q38-full')")
    files['b1/exclusive_window.py']=monitor.encode()
    manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}
    files['source-manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    output.mkdir(parents=True,exist_ok=False)
    archive=output/'input.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for name,raw in files.items():
            info=tarfile.TarInfo(name);info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    result=dict(status='PREPARED_NO_NPU_STARTED',implementation_sha256=proof['implementation_sha256'],
        source_manifest_sha256=hashlib.sha256(files['source-manifest.json']).hexdigest(),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest))
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def launch(output,p5b_review,*,demo_review=None):
    output=Path(output);review=Path(p5b_review);gate=json.loads(review.read_bytes())
    if gate.get('status')!='P5_B_DELIVERY_VERIFIED' or gate.get('chains_reviewed')!=49:raise ValueError('B1_REQUIRES_COMPLETED_P5_B')
    controller='b1_controller.py'
    if demo_review is not None:
        demo=json.loads(Path(demo_review).read_bytes())
        if demo.get('status')!='P5_B1_DELIVERY_VERIFIED':raise ValueError('B1_DEMO_REQUIRES_VERIFIED_RELEASE')
        controller='b1_demo_controller.py'
    record=json.loads((output/'prepare.json').read_bytes());archive=output/'input.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=record['archive_sha256']:raise ValueError('B1_PREPARED_ARCHIVE_CHANGED')
    if (output/'launch.json').exists():raise ValueError('B1_ALREADY_LAUNCHED')
    script='''import base64,hashlib,io,json,pathlib,subprocess,tarfile,time
raw=base64.b64decode(PAYLOAD)
assert hashlib.sha256(raw).hexdigest()==SHA
root=pathlib.Path('/home/dcat-q38-full-20261201')/('b1-'+str(time.time_ns()));root.mkdir()
source=root/'source';source.mkdir()
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
 for m in t.getmembers():assert m.isfile() and (source/m.name).resolve().is_relative_to(source)
 t.extractall(source)
manifest=json.loads((source/'source-manifest.json').read_bytes())
for name,item in manifest.items():
 data=(source/name).read_bytes();assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
log=(root/'controller.log').open('w')
p=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(source/'experiments/q38_a2_full_20261201'/CONTROLLER),str(root)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(root=str(root),pid=p.pid)))
'''.replace('CONTROLLER',repr(controller)).replace('SHA',repr(record['archive_sha256'])).replace('PAYLOAD',repr(base64.b64encode(archive.read_bytes()).decode()))
    # Substitute metadata before inserting arbitrary base64: its alphabet can
    # contain the placeholder text. Compile before any remote side effect.
    compile(script,'b1-launch-transfer','exec')
    run=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=script,text=True,capture_output=True)
    if run.returncode:
        (output/'launch-error.txt').write_text(run.stderr,encoding='utf8')
        raise RuntimeError('B1_LAUNCH_FAILED:'+run.stderr[-1200:])
    result={**record,**json.loads(run.stdout),'p5b_review_sha256':hashlib.sha256(review.read_bytes()).hexdigest(),'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'status':'LAUNCHED'}
    (output/'launch.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--primary');p.add_argument('--output',required=True);p.add_argument('--p5b-review');p.add_argument('--demo-review');a=p.parse_args()
    if a.p5b_review:result=launch(a.output,a.p5b_review,demo_review=a.demo_review)
    elif a.primary:result=prepare(primary=a.primary,output=a.output)
    else:p.error('--primary prepares; --p5b-review launches the prepared archive')
    print(json.dumps(result))
