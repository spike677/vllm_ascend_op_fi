"""Prepare and optionally launch an isolated r2 acceptance window from checked wheels."""
import argparse,base64,hashlib,io,json,subprocess,sys,tarfile,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RELEASE=ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203'
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r4-display-20261204'

def prepare(candidate,optional,install,cpu,kind,output,only_rows=None):
    candidate,optional,install,cpu,output=map(Path,(candidate,optional,install,cpu,output))
    sys.path[:0]=[str(ROOT),str(ROOT/'experiments/q38_a2_full_20261201')]
    from freeze_candidate import build
    proof=build(ROOT,candidate,install,RELEASE/'native',cpu)
    checked=json.loads(install.read_bytes());proof['runtime_sha256']=checked['runtime_sha256']
    reference=json.loads((ROOT/'releases/blue-q38-a2-v1-p5-b1-20261204-r3/registration/formal-registry.json').read_bytes())
    old=json.loads((RELEASE/'registration/formal-registry.json').read_bytes())
    # Preserve the r2 accepted records and templates byte-for-byte; only release identity transitions.
    reference.update(runtime_sha256=proof['runtime_sha256'],implementation_sha256=proof['implementation_sha256'])
    reference['transition'].update(target_implementation_sha256=proof['implementation_sha256'],review_sha256=hashlib.sha256((DOC/'impact-review.json').read_bytes()).hexdigest())
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    validate(reference)
    plan=json.loads((ROOT/'docs/cli-output-preview-20261204/corrected-demo/typical-rows.json').read_bytes())
    profiles={'text3':'text_1024_tokens4','text':'text_1024_tokens4','visual':'vision_deterministic_64_tokens4','batch':'text_1024_batch8_tokens4','8k':'text_8192_tokens4','communication':'text_1024_tokens16'}
    profile=profiles[kind]
    if kind=='text3':demos=[next(r for r in plan['rows'] if r['row']==i) for i in (7,14,30)]
    else:demos=[r for r in plan['rows'] if r.get('profile')==profile and (kind!='text' or r['row'] not in (7,14,30))]
    if kind=='text':
        demos.sort(key=lambda r: ((0 if r['row']==40 else 1 if r['row']==23 else 2), r['row']))
    if kind=='visual':
        from tools.b1_r2.visual_template import VISUAL_NAMES
        demos=[dict(row=next((r['row'] for r in demos if r['mechanism']==n),0),mechanism=n) for n in sorted(VISUAL_NAMES)]
    if only_rows is not None:
        wanted={int(v) for v in only_rows.split(',')}
        pool=[r for r in plan['rows'] if r.get('profile')==profile] if kind=='text3' else demos
        demos=[r for r in pool if r['row'] in wanted and not r.get('secondary',False)]
        if {r['row'] for r in demos}!=wanted:raise ValueError('EXPLICIT_DEMO_ROWS_NOT_IN_PROFILE')
    # Two library rows may intentionally share one variant and one test.
    names=list(dict.fromkeys(r['mechanism'] for r in demos))
    job=dict(kind=kind,profile=profile,mechanisms=names,demos=demos,source_commit=proof['source_commit'],implementation_sha256=proof['implementation_sha256'],optional_wheel_sha256=hashlib.sha256(optional.read_bytes()).hexdigest())
    files={'formal-registry.json':(json.dumps(reference,indent=2)+'\n').encode(),
           'provenance.json':(json.dumps(proof,indent=2)+'\n').encode(),
           'job.json':(json.dumps(job,indent=2)+'\n').encode(),
           'typical-rows.json':(ROOT/'docs/cli-output-preview-20261204/corrected-demo/typical-rows.json').read_bytes()}
    for p in (candidate/'wheels').glob('*.whl'):files['wheels/'+p.name]=p.read_bytes()
    files['wheels/'+optional.name]=optional.read_bytes()
    for p in (RELEASE/'native').iterdir():
        if p.is_file():files['native/'+p.name]=p.read_bytes()
    for name in ('window.py','demo.py'):files[name]=(Path(__file__).parent/name).read_bytes()
    if kind in ('batch','8k','communication'):
        files['special_demo.py']=(Path(__file__).parent/'special_demo.py').read_bytes()
    monitor=(ROOT/'experiments/historical_three_qwen38_20261130/exclusive_window.py').read_text()
    monitor=monitor.replace("c['Config'].get('Labels',{}).get", "(c['Config'].get('Labels') or {}).get").replace("=='historical-three'", "in ('historical-three','q38-full')")
    files['exclusive_window.py']=monitor.encode()
    if kind=='visual':
        from tools.effect_visual_runner import fixture_images
        images,identity=fixture_images();files['image.png']=base64.b64decode(images[0].split(',',1)[1])
        files['image-identity.json']=(json.dumps(identity[0],indent=2)+'\n').encode()
    if kind=='8k':
        prompt=ROOT/'.codex-tmp/r2-cpu/long-prompt.json'
        if not prompt.is_file():raise ValueError('EXACT_4608_TOKEN_PROMPT_REQUIRED')
        ids=json.loads(prompt.read_bytes());assert len(ids)==4608 and all(type(x)is int for x in ids)
        files['long-prompt.json']=prompt.read_bytes()
    output.mkdir(parents=True,exist_ok=False)
    manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}
    files['manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for n,b in files.items():
            info=tarfile.TarInfo(n);info.size=len(b);tf.addfile(info,io.BytesIO(b))
    result=dict(status='PREPARED_NOT_RUN',kind=kind,implementation_sha256=proof['implementation_sha256'],runtime_sha256=proof['runtime_sha256'],
                archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),source_commit=proof['source_commit'])
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'provenance.json').write_bytes(files['provenance.json']);(output/'formal-registry.json').write_bytes(files['formal-registry.json'])
    return result

def launch(output):
    output=Path(output);record=json.loads((output/'prepare.json').read_bytes());raw=(output/'input.tar.gz').read_bytes()
    if (output/'launch.json').exists():raise ValueError('WINDOW_ALREADY_LAUNCHED')
    assert hashlib.sha256(raw).hexdigest()==record['archive_sha256']
    code='''import base64,hashlib,io,json,pathlib,shutil,subprocess,tarfile,time
assert shutil.disk_usage('/home').free>=15*1024**3,'HOME_FREE_BELOW_15_GIB'
assert not pathlib.Path('/run/dcatpfi/current/index.json').exists(),'EXISTING_INDEX_PRESERVED'
raw=base64.b64decode(PAYLOAD);assert hashlib.sha256(raw).hexdigest()==SHA
root=pathlib.Path('/home/dcat-q38-full-20261201')/('r4-'+KIND+'-'+str(time.time_ns()));source=root/'source';source.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
 for m in tf.getmembers():assert m.isfile() and (source/m.name).resolve().is_relative_to(source)
 tf.extractall(source)
process=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(source/'window.py'),str(root)],stdout=(root/'controller.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(root=str(root),pid=process.pid)))
'''.replace('KIND',repr(record['kind'])).replace('SHA',repr(record['archive_sha256'])).replace('PAYLOAD',repr(base64.b64encode(raw).decode()))
    compile(code,'r2-launch','exec')
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-3000:])
    value=dict(record,**json.loads(p.stdout),status='LAUNCHED');(output/'launch.json').write_text(json.dumps(value,indent=2)+'\n')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--launch',action='store_true')
    for n in ('candidate','optional','install','cpu'):p.add_argument('--'+n)
    p.add_argument('--kind',choices=('text3','text','visual','batch','8k','communication'))
    p.add_argument('--only-rows')
    a=vars(p.parse_args());go=a.pop('launch')
    print(json.dumps(launch(a['output']) if go else prepare(**a)))
