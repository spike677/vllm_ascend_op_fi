"""Package the display-only r4 after its four-row final A2 review."""
import argparse,hashlib,json,re,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r4-display-20261204'
TAG='blue-q38-a2-v1-p5-b1-20261204-r4'
BASE=ROOT/'releases/blue-q38-a2-v1-p5-b1-20261204-r3'
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def build(output,originals):
    out=Path(output).resolve();windows=list(map(Path,originals));originals=windows[0]
    review=load(DOC/'a2-review.json');assert review['status']=='PASSED' and {r['row'] for r in review['rows']}=={7,14,30,40}
    assert all((r['row']==7 and r['previous_comparison']=='NEW_MLP_DEMO_NO_INPUT_GAIN_SUBSTITUTION') or (r['row']!=7 and r['previous_comparison']['status']=='EXACT_MATCH' and r['previous_hidden_exact'] and r['previous_answers_exact']) for r in review['rows'])
    report_text=(DOC/'a2-review.md').read_text(encoding='utf8')
    for row in review['rows']:
        fmt=lambda x:'N/A' if x is None else str(x)
        assert '| '+str(row['row'])+' | '+fmt(row['summary']['delta_nll_mean'])+' | '+fmt(row['summary']['ppl_ratio'])+' | ' in report_text,'HUMAN_REPORT_NUMERIC_MISMATCH'
    source=review['source_commit'];implementation=review['implementation_sha256'];effect=review['optional_wheel_sha256']
    cpu=load(DOC/'cpu.json');counts=json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})',cpu['output'])[1])
    assert cpu['exit_code']==0 and counts['tests']>=833 and counts['failures']==counts['errors']==0
    install=load(DOC/'install.json');assert install['passed'] and install['source_commit']==source
    optional=load(DOC/'optional-install.json');assert optional['exit_code']==0
    replay=load(DOC/'replay.json');assert replay['status']=='PASSED'
    byteproof=load(DOC/'shared-byte-comparison.json');assert byteproof['status']=='ALL_WORKER_MECHANISM_NATIVE_SOURCE_IDENTICAL'
    for f in byteproof['files']:assert f['identical'] and sha(ROOT/f['path'])==f['sha256'],f['path']
    candidate=ROOT/'.codex-tmp/r4/candidate-final';assert load(candidate/'candidate-manifest.json')['source_commit']==source
    tested=load(originals/'source/manifest.json')
    assert all(optional['files'][n]==v['sha256'] for n,v in tested.items() if n.startswith('wheels/')),'OPTIONAL_TEST_USED_DIFFERENT_WHEELS'
    assert [p.resolve() for p in windows]==[Path(w['root']).resolve() for w in review['windows']]
    for p in windows:
        job=load(p/'source/job.json')
        assert job['source_commit']==source and job['implementation_sha256']==implementation
        assert sha(p/'summary.json')==next(w['summary_sha256'] for w in review['windows'] if Path(w['root']).resolve()==p.resolve())
        other=load(p/'source/manifest.json')
        assert all(other[n]==v for n,v in tested.items() if n.startswith('wheels/') or n in ('demo.py','window.py'))
    for name in ('demo.py','window.py'):
        assert sha(ROOT/'tools/b1_r4'/name)==tested[name]['sha256'],('TOOL_CHANGED_AFTER_A2',name)
    out.mkdir(parents=True,exist_ok=False)
    for folder in ('native','host-entry','demo'):
        shutil.copytree(BASE/folder,out/folder)
    shutil.copytree(candidate,out/'candidate');shutil.copytree(candidate/'wheels',out/'wheels')
    shutil.copytree(ROOT/'.codex-tmp/r4/optional',out/'optional',ignore=shutil.ignore_patterns('__pycache__'))
    wheels=list((out/'optional').glob('*.whl'));assert len(wheels)==1 and sha(wheels[0])==effect
    for w in (out/'wheels').glob('*.whl'):
        assert sha(w)==tested['wheels/'+w.name]['sha256']
    wheel_proof=load(DOC/'wheel-byte-comparison.json');assert wheel_proof['status']=='EXACT_MATCH'
    actual_protected={}
    for w in (out/'wheels').glob('*.whl'):
        with zipfile.ZipFile(w) as z:
            for n in z.namelist():
                if n in wheel_proof['files']:actual_protected[n]=hashlib.sha256(z.read(n)).hexdigest()
    assert actual_protected==wheel_proof['files'],'PROTECTED_WHEEL_BYTES_CHANGED'
    (out/'registration').mkdir();shutil.copyfile(ROOT/'.codex-tmp/r4/window-final/formal-registry.json',out/'registration/formal-registry.json')
    registry=load(out/'registration/formal-registry.json');assert registry['implementation_sha256']==implementation
    for k,n in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items():
        assert sha(out/'native'/n)==sha(BASE/'native'/n)==registry['native_sha256'][k]
    shutil.copytree(DOC,out/'docs');shutil.copytree(ROOT/'tools/b1_r4/yellow-compat',out/'yellow-compat',ignore=shutil.ignore_patterns('__pycache__'))
    history=out/'docs/history';history.mkdir(exist_ok=True)
    if (out/'docs/state.json').is_file():(out/'docs/state.json').rename(history/'state-at-pack.json')
    for pattern in ('cpu-before-*.json','install-before-*.json'):
        for p in (out/'docs').glob(pattern):p.rename(history/p.name)
    (out/'tools').mkdir()
    for name in ('prepare_deployment.py','host_setup.sh','rollback.sh'):
        shutil.copyfile(BASE/'tools'/name,out/'tools'/name)
    shutil.copyfile(ROOT/'tools/b1_r4/host_setup.py',out/'tools/host_setup.py')
    shutil.copyfile(originals/'source/exclusive_window.py',out/'tools/exclusive_window.py')
    shutil.copyfile(ROOT/'tools/merge_cfe.py',out/'tools/merge_cfe.py')
    shutil.copyfile(ROOT/'tools/b1_r4/demo.py',out/'demo/demo.py')
    for p in (out/'host-entry/dcat',out/'host-entry/dcatpfi-registry',out/'demo/demo.sh'):
        p.write_text(p.read_text().replace('/opt/dcatpfi-r3','/opt/dcatpfi-r4').replace('/opt/tool_0113_r3','/opt/tool_0113_r4'),encoding='utf8',newline='\n')
    plan=load(ROOT/'docs/cli-output-preview-20261204/corrected-demo/typical-rows.json')
    for row in plan['rows']:
        if row.get('mechanism'):
            row['r2_status']=row.get('status');row['status']='AWAIT_R4_OWNER_MANUAL_SCREENSHOT'
            found=next((r for r in review['rows'] if r['row']==row['row'] and r['mechanism']==row['mechanism']),None)
            if found:row.update(status='R4_A2_DISPLAY_AND_EFFECT_REVIEWED',evidence='docs/a2-review.json',measurement=found.get('summary'))
    store(out/'demo/typical-rows.json',plan)
    (out/'evidence').mkdir()
    for i,window in enumerate(windows,1):
        dest=out/'evidence'/('window'+str(i));dest.mkdir()
        shutil.copyfile(window.parent/'originals.tar.gz',dest/'final-originals.tar.gz')
        shutil.copyfile(window.parent/'collection.json',dest/'full-originals-manifest.json')
        for name in ('summary.json','host.log','vllm.log','duplicate-cfe-list.stdout','duplicate-cfe-list.stderr'):
            if (window/name).is_file():shutil.copyfile(window/name,dest/name)
        for row in window.glob('row-*'):
            if row.is_dir():shutil.copytree(row,dest/row.name)
        shutil.copyfile(window/'service/vllm-host.log',dest/'vllm-host.log')
    files=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()]
    manifest=dict(status='P5_B1_R4_VERIFIED',tag=TAG,source_commit=source,implementation_sha256=implementation,
       runtime_sha256=registry['runtime_sha256'],optional_wheel_sha256=effect,baseline_tag='blue-q38-a2-v1-p5-b1-20261204-r3',
       files=files,qualification='No Worker, mechanism, Native or A3 qualification change',a2_reviewed_rows=[7,14,30,40],a2_windows=len(windows),
       notes=['Yellow continues r2 until explicitly switching; fixed LATEST is unchanged.','Read the JSON_FILE original, not screen text.','Other screenshot rows await owner manual execution; r2 history is not r4 retest.'])
    store(out/'manifest.json',manifest)
    (out/'SHA256SUMS').write_text(''.join(f['sha256']+'  '+f['path']+'\n' for f in files)+sha(out/'manifest.json')+'  manifest.json\n',encoding='utf8',newline='\n')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    result=dict(status='PACKED_NOT_TAGGED',tag=TAG,source_commit=source,zip_path=archive.relative_to(ROOT).as_posix(),zip_sha256=sha(archive),manifest_sha256=sha(out/'manifest.json'))
    print(json.dumps(result));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--originals',action='append',required=True);build(**vars(p.parse_args()))
