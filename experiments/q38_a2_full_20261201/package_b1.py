"""Package only independently reviewed B.1 originals and immutable candidates."""
import argparse, hashlib, json, shutil, zipfile, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
def load(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,code):
    if not ok: raise ValueError(code)
def save(p,value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')

def package(primary,originals,review,cpu,output,tag):
    primary,originals,review,cpu,output=map(lambda p:Path(p).resolve(),(primary,originals,review,cpu,output))
    check=load(review)
    require(check.get('status')=='B1_TECHNICAL_AND_MATH_VERIFIED' and check.get('answer_review',{}).get('abnormal_demonstration_confirmed') is True,'B1_INDEPENDENT_REVIEW_REQUIRED')
    require(check.get('reference_host',{}).get('status')=='REFERENCE_HOST_A2_VERIFIED','B1_REFERENCE_HOST_REVIEW_REQUIRED')
    p5b=load(primary/'experiments/q38_a2_full_20261201/P5-B-independent-review.json')
    require(p5b.get('status')=='P5_B_DELIVERY_VERIFIED' and p5b.get('chains_reviewed')==49,'P5_B_MUST_BE_COMPLETE')
    require(load(cpu)['exit_code']==0,'B1_FINAL_CPU_REQUIRED')
    proof=load(HERE/'b1-f3268027-provenance.json')
    candidate=HERE/'evidence/b1-f3268027-candidate'
    cm=load(candidate/'candidate-manifest.json')
    require(cm['source_commit']==proof['source_commit'],'B1_SOURCE_MISMATCH')
    require(not output.exists() and not output.with_suffix('.zip').exists(),'B1_NEW_RELEASE_DIRECTORY_REQUIRED')
    output.mkdir(parents=True)
    def cp(src,name):
        src=Path(src);dst=output/name
        require(src.is_file() and not dst.exists(),'B1_FILE_MISSING_OR_DUPLICATE:'+str(name))
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        require(sha(src)==sha(dst),'B1_COPY_CHANGED')
    for row in cm['files']:
        require(sha(candidate/row['path'])==row['sha256'],'B1_CANDIDATE_CHANGED')
        cp(candidate/row['path'],Path('candidate')/row['path'])
    for name in ('candidate-manifest.json','SHA256SUMS'):cp(candidate/name,Path('candidate')/name)
    wheel=HERE/'evidence/optional-effect-candidate-r4/wheels/dcatpfi_effect-0.1.0rc1-py3-none-any.whl'
    require(sha(wheel)=='30cd4e01c014459148a3a15c3daa084e18a85008224357dea38dcc8eaebf55ca','OPTIONAL_WHEEL_CHANGED')
    cp(wheel,Path('optional')/wheel.name)
    preparation=load(HERE/'B1-artifacts-preparation.json')
    require(preparation['implementation_sha256']==proof['implementation_sha256'],'B1_ARTIFACT_IDENTITY_CHANGED')
    for name,row in preparation['files'].items():
        require(sha(row['path'])==row['sha256'],'B1_ARTIFACT_BYTES_CHANGED');cp(row['path'],name)
    # Full per-site originals can exceed GitHub's single-file limit. Deliver
    # the byte-preserving collected archive, not duplicated expanded JSON.
    collection=load(originals/'collection.json')
    require(sha(originals/'originals.tar.gz')==collection['archive_sha256'],'B1_ORIGINAL_ARCHIVE_CHANGED')
    cp(originals/'originals.tar.gz','evidence/originals.tar.gz')
    cp(originals/'collection.json','evidence/collection.json')
    cp(review,'reports/independent-review.json');cp(cpu,'reports/cpu.json')
    reports=('b1-f3268027-provenance.json','b1-f3268027-install-check.json','b1-shared-byte-comparison.json','b1-impact-review.json','b1-reference-install-r5.json','b1-historical-four-reference.json','optional-effect-install-r4.json','legacy-entry-actual-r5.json','B1-artifacts-preparation.json')
    for name in reports:cp(HERE/name,Path('reports')/name)
    for name in ('dcat','dcatpfi-registry','demo.sh'):cp(REPO/'tools/legacy-cfe-bin'/name,Path('host-entry')/name)
    for name in ('merge_cfe.py','bind_acceptance_frontend.py','check_legacy_dcat_matrix.py','check_legacy_entry.py'):
        cp(REPO/'tools'/name,Path('tools')/name)
    for p in sorted((REPO/'optional_effect').rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and not any(x.endswith('.egg-info') for x in p.parts) and 'build' not in p.parts:
            cp(p,Path('optional-source')/p.relative_to(REPO/'optional_effect'))
    for name in ('b1_controller.py','b1_demo_controller.py','b1_host_driver.py','b1_probe.py','b1_extension.py','b1_service.py','b1_control_view.py','b1_measurement_archive.py','b1_reference_plan.py','b1_reference_stress.py','start_b1.py','collect_b1.py','review_b1.py','review_b1_reference.py','preflight_b1.py','environment_review_capture.py','package_b1.py','dcat_smoke.py','verify_b1_delivery.py'):
        cp(HERE/name,Path('build-tools')/name)
    tested=load(originals/'source/source-manifest.json');cpu_files=load(cpu)['files'];reference_files={}
    for path in sorted((REPO/'reference_host').rglob('*.py')):
        name=path.relative_to(REPO).as_posix();digest=sha(path)
        require(tested.get(name,{}).get('sha256')==digest and cpu_files.get(name)==digest,'REFERENCE_HOST_NOT_TESTED:'+name)
        cp(path,Path('reference-host')/path.relative_to(REPO/'reference_host'));reference_files[name]=digest
    for name in ('b1_controller.py','b1_demo_controller.py','b1_host_driver.py','b1_probe.py','b1_extension.py',
                 'b1_service.py','b1_measurement_archive.py','b1_reference_plan.py','b1_reference_stress.py'):
        path=HERE/name;key=path.relative_to(REPO).as_posix();digest=sha(path)
        require(tested.get(key,{}).get('sha256')==digest,'REFERENCE_HARNESS_CHANGED_AFTER_NPU:'+key)
        reference_files[key]=digest
    for name in ('dcat','dcatpfi-registry','demo.sh'):
        key='tools/legacy-cfe-bin/'+name;digest=sha(REPO/key)
        require(tested.get(key,{}).get('sha256')==digest,'REFERENCE_FRONTEND_CHANGED_AFTER_NPU:'+key)
        reference_files[key]=digest
    save(output/'reports/reference-host-tested-files.json',dict(files=reference_files,
        source_manifest_sha256=sha(originals/'source/source-manifest.json'),worker_changed=False))
    cp(HERE/'verify_b1_delivery.py','verify_delivery.py')
    historical=primary/'experiments/q38_a2_full_20261201/evidence/P5-B-R7-records/registration'
    cp(historical/'49-effects.json','historical-reference/49-effects.json')
    effects={r['mechanism']:r for r in load(historical/'49-effects.json')['items']}
    for name in ('18.variance_under4','external.row14_int8_token_post','external.module_input_gain'):
        ref=effects[name]['historical_acceptance_scalar'];old=historical/ref['path']
        require(sha(old)==ref['sha256'],'B1_HISTORICAL_REFERENCE_CHANGED')
        cp(old,Path('historical-reference')/ref['path'])
    docs=REPO/'docs/worker_core_v1/q38_a2_full_20261201'
    for p in sorted(docs.iterdir()):
        if p.is_file() and (p.name.startswith(('b1-','P5-B1-','legacy-','environment-applicability-')) or p.name in ('v1-decision-log.md','yellow-six-command-outputs.json')):
            cp(p,Path('docs')/p.name)
    cp(docs/'P5-B1-handoff.md','README.md')
    # Keep the actual tested document. The unverified 910B3 fixture remains
    # under evidence only, never under installable registration.
    cp(originals/'evidence/normal/formal-registry.json','registration/formal-registry.json')
    cp(originals/'evidence/normal/frontend-l3.json','registration/demo-and-stress-l3.json')
    cp(originals/'evidence/normal/cfe.cnf','registration/demo-and-stress.cfe')
    cp(primary/'experiments/q38_a2_full_20261201/P5-B-independent-review.json','reports/p5b-independent-review.json')
    cp(primary/'releases/blue-q38-a2-v1-p5-b-20261203/manifest.json','reports/p5b-manifest.json')
    files=[dict(path=p.relative_to(output).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.rglob('*')) if p.is_file()]
    result=dict(schema='dcat.q38.p5b1.delivery.v1',status='P5_B1_VERIFIED',tag=tag,source_commit=proof['source_commit'],implementation_sha256=proof['implementation_sha256'],files=files,
        reference_host_and_delivery_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        p5b_zip_sha256=p5b['zip_sha256'],normal_registry_sha256=sha(output/'registration/formal-registry.json'),
        scope='P5-B 49 unchanged mechanism paths; bounded reference host; 18/row14 consecutive requests; five persistent growth classes; normal/unverified smoke; three four-question demonstrations; not A3 qualification',
        screenshots='AWAIT_OWNER_REAL_SCREENSHOTS; no fabricated images',
        test_fixture='evidence/unverified expected 910B3 is TEST ONLY; actual 910B4 retained')
    save(output/'manifest.json',result)
    (output/'SHA256SUMS').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in files)+sha(output/'manifest.json')+'  manifest.json\n',encoding='utf8',newline='\n')
    with zipfile.ZipFile(output.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(output).as_posix())
    return dict(status='B1_PACKAGED_REQUIRES_UNPACK_VERIFICATION',zip=str(output.with_suffix('.zip')),zip_sha256=sha(output.with_suffix('.zip')),manifest_sha256=sha(output/'manifest.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('primary','originals','review','cpu','output','tag'):p.add_argument('--'+key,required=True)
    print(json.dumps(package(**vars(p.parse_args()))))
