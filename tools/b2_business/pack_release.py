"""Assemble B.2 only after 49 fresh chains, L3 and installed formal admission."""
import argparse,hashlib,json,re,shutil,subprocess,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201'
load=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def build(candidate,authority,admission,output,tag,gates):
    candidate,authority,admission,output=map(Path,(candidate,authority,admission,output))
    gate=load(admission);compiled=load(authority/'compile-review.json');registry=load(authority/'formal-registry.json')
    gates=load(gates)
    def checked(key):
        ref=gates[key];path=ROOT/ref['path']
        if sha(path)!=ref['sha256']:raise ValueError('GATE_INPUT_CHANGED:'+key)
        return load(path)
    plan=checked('plan');names={r['mechanism'] for r in plan['items']}
    text_only=gate.get('status')=='TEXT_FORMAL_MIGRATION_VERIFIED'
    expected_admission={r['mechanism'] for r in plan['items'] if not text_only or r['profile']=='text_1024_tokens4'}
    if text_only and (gate.get('scope_decision')!='e1d5a92a-text-only-host-migration' or len(expected_admission)!=36 or 'migration' not in gates):raise ValueError('APPROVED_TEXT_SCOPE_REQUIRED')
    if len(names)!=49 or gate.get('status') not in ('ALL_FORMAL_PROFILES_VERIFIED','TEXT_FORMAL_MIGRATION_VERIFIED'):raise ValueError('FORMAL_ADMISSION_GATE_REQUIRED')
    if set(gate['mechanisms'])!=expected_admission or gate['registry_sha256']!=sha(authority/'formal-registry.json'):
        raise ValueError('FINAL_REGISTRY_ADMISSION_MISMATCH')
    if compiled['registered']!=49 or registry['implementation_sha256']!=plan['implementation_sha256']:
        raise ValueError('FRESH_49_L3_REQUIRED')
    installed=checked('install');cpu=checked('cpu')
    if not installed['passed'] or cpu['exit_code']!=0:raise ValueError('FULL_CPU_AND_INSTALL_REQUIRED')
    counts=json.loads(re.search(r'CPU_RESULT=(\{[^\n]+\})',cpu['output'])[1])
    if counts!=gates['full_cpu_counts'] or counts['tests']<1 or counts['failures'] or counts['errors'] or cpu['modules']!=gates['full_cpu_modules']:raise ValueError('FULL_CPU_GATE_REQUIRED')
    manifest=load(candidate/'candidate-manifest.json');source=manifest['source_commit']
    changed=subprocess.check_output(['git','diff','--name-only',source,'--','src','fault_injection','dcatpfi_tools','native_execution_strategy','engineering_closure'],cwd=ROOT,text=True).strip()
    if changed:raise ValueError('PRODUCT_CHANGED_AFTER_TEST:'+changed)
    for item in manifest['files']:
        if sha(candidate/item['path'])!=item['sha256']:raise ValueError('CANDIDATE_FILE_CHANGED:'+item['path'])
    queue=checked('queue')
    if queue['status']!='ALL_FINAL_CHAINS_VERIFIED_L3_PENDING':raise ValueError('ALL_CHAINS_REQUIRED')
    source_impl=plan['implementation_sha256'];originals_store=authority
    migration=None
    if 'migration' in gates:
        migration=checked('migration')
        if (migration['status']!='REVIEWED_HOST_MIGRATION_PASSED'
            or migration['target_implementation_sha256']!=plan['implementation_sha256']
            or migration['formal_admission_sha256']!=sha(admission)
            or migration['target_registry_sha256']!=sha(authority/'formal-registry.json')):
            raise ValueError('MIGRATION_COMPLETION_REQUIRED')
        source_impl=migration['source_implementation_sha256'];originals_store=Path(migration['source_authority']['path'])
        if sha(originals_store/'formal-registry.json')!=migration['source_authority']['registry_sha256']:
            raise ValueError('MIGRATION_SOURCE_REGISTRY_CHANGED')
        source_registry=load(originals_store/'formal-registry.json')
        if registry['records']!=source_registry['records'] or registry['transition']['source_implementation_sha256']!=source_impl:
            raise ValueError('MIGRATION_SOURCE_L3_REWRITTEN')
        from tools.b2_business.admission_demo import REPRESENTATIVES
        required_representatives={'18.api_half','external.row14_int8_token_post'} if text_only else REPRESENTATIVES
        if set(gate.get('reviewed_migration',{}).get('representatives',[]))!=required_representatives:
            raise ValueError('MIGRATION_REPRESENTATIVE_EQUIVALENCE_REQUIRED')
    reviews=[]
    for group in queue['groups']:
        review=load(group['review'])
        if review['status']!='B2_FINAL_CHAINS_VERIFIED' or review['implementation_sha256']!=source_impl:raise ValueError('CURRENT_CHAIN_REVIEW_REQUIRED')
        reviews.append(dict(path=group['review'],sha256=sha(group['review']),archive_sha256=group['archive_sha256'],remote_root=group['root']))
    output.mkdir(parents=True,exist_ok=False)
    from tools.b2_business.release_inputs import copy_assets
    prior_assets=copy_assets(output)
    shutil.copytree(candidate,output/'candidate');shutil.copytree(candidate/'wheels',output/'wheels')
    # The delivery contract calls for the original SHA index. Keep the full
    # verified evidence store intact; it is not needed by runtime admission.
    registration=output/'registration';registration.mkdir()
    originals=[]
    for path in sorted(authority.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(authority)
        if relative.parts[0]!='originals':
            destination=registration/relative;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,destination)
    for path in sorted((originals_store/'originals').rglob('*')):
        if not path.is_file():continue
        digest=sha(path)
        if path.name!=digest:raise ValueError('AUTHORITY_ORIGINAL_SHA_CHANGED:'+str(path))
        originals.append(dict(path=path.relative_to(originals_store).as_posix(),bytes=path.stat().st_size,sha256=digest))
    save(registration/'originals-index.json',dict(status='VERIFIED_ORIGINALS_RETAINED_OUTSIDE_INSTALLATION_ZIP',
        retained_authority_root=str(originals_store.resolve()),files=originals,
        bytes=sum(x['bytes'] for x in originals),window_archives=reviews,
        note='Runtime uses formal-registry.json. Full offline evidence replay requires the indexed retained originals; no originals were deleted or rewritten.'))
    native=ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/native';shutil.copytree(native,output/'native')
    for role,file in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items():
        if sha(output/'native'/file)!=registry['native_sha256'][role]:raise ValueError('NATIVE_CHANGED:'+role)
    (output/'optional').mkdir();optional=ROOT/'.codex-tmp/b2/optional-share/dcatpfi_effect-0.1.0rc1-py3-none-any.whl';shutil.copy2(optional,output/'optional'/optional.name)
    (output/'tools').mkdir(exist_ok=True)
    for file in ('host_setup.py','prepare_deployment.py','launch-profile.sh'):shutil.copy2(Path(__file__).with_name(file),output/'tools'/file)
    shutil.copy2(ROOT/'tools/merge_cfe.py',output/'tools/merge_cfe.py')
    for file in ('demo.py','special_demo.py','business_endpoint.py'):shutil.copy2(Path(__file__).with_name(file),output/'demo'/file)
    shutil.copy2(authority/'registered.cfe',output/'demo/registered.cfe')
    typical=load(output/'demo/typical-rows.json')
    for row in typical['rows']:
        if not row.get('mechanism'):continue
        if row['mechanism'] not in names:raise ValueError('DEMO_MECHANISM_OUTSIDE_FINAL_SCOPE')
        history={k:row.pop(k) for k in ('status','measurement','answer_changed','evidence_review','evidence','r2_status','result_annotation') if k in row}
        row.update(status='B2_REGISTERED_AWAIT_OWNER_SCREENSHOT',historical_r4=history)
    save(output/'demo/typical-rows.json',typical)
    for path in (output/'host-entry/dcat',output/'host-entry/dcatpfi-registry',output/'demo/demo.sh'):
        path.write_text(path.read_text().replace('/opt/dcatpfi-r4','/opt/dcatpfi-b2').replace('/opt/tool_0113_r4','/opt/tool_0113_b2'),encoding='utf-8',newline='\n')
    demo=output/'demo/demo.sh'
    demo.write_text(demo.read_text().replace('--output ', '--ready /opt/dcatpfi-b2/service/ready.json --output '),encoding='utf-8',newline='\n')
    shutil.copytree(ROOT/'tools/b1_r4/yellow-compat',output/'yellow-compat',ignore=shutil.ignore_patterns('__pycache__'))
    docs=output/'docs';docs.mkdir()
    save(docs/'r4-assets-provenance.json',prior_assets)
    for name in ('b2-release-checklist-20261205.md','b2-inference-report-20261205.md','b2-report-scope-20261205.json',
                 'b2-worker-shared-byte-comparison-20261205.json','b2-worker-trial-review-20261205.json','b2-single-ingress-20261205.md',
                 'b2-single-ingress-source-transition-20261205.json','b2-worker-migration-root-cause-20261205.json',
                 'b2-worker-candidate-provenance-20261205.json','b2-tool-cpu-review-20261205.json',
                 'b2-worker-registration-plan-20261205.json','b2-worker-registration-queue-20261205.json',
                 'b2-screenshot-preparation-20261205.md','b2-formal-technical-reference-20261205.json',
                 'b2-formal-preflight-20261205.json','b2-formal-queue-launch-20261205.json',
                 'b2-worker-authority-review-20261205.json','b2-worker-candidate-gates-20261205.json'):
        shutil.copy2(DOC/name,docs/name)
    for row in reviews:shutil.copy2(row['path'],docs/Path(row['path']).name)
    shutil.copy2(admission,docs/'formal-admission-review.json')
    if migration:
        save(docs/'host-migration-review.json',migration)
        shutil.copy2(DOC/'b2-scheduler-tool-cpu-review-20261205.json',docs/'b2-scheduler-tool-cpu-review-20261205.json')
        for name in ('b2-capability-cache-review-20261205.md','b2-configure-deadline-impact-20261205.md','b2-scheduler-fix-review-20261205.md'):
            shutil.copy2(DOC/name,docs/name)
        for name in ('b2-cache-formal-preflight-20261205.json','b2-cache-formal-queue-launch-20261205.json','b2-final-candidate-gates-20261205.json','b2-scheduler-formal-timing-20261205.json','b2-scheduler-formal-preflight-20261205.json','b2-scheduler-formal-queue-launch-20261205.json'):
            shutil.copy2(DOC/name,docs/name)
        for key in ('provenance','comparison','migration'):
            ref=gates[key];shutil.copy2(ROOT/ref['path'],docs/Path(ref['path']).name)
    save(docs/'cpu.json',cpu);save(docs/'install.json',installed);save(docs/'originals-index.json',reviews)
    (output/'README.md').write_text((DOC/'b2-delivery-guide-20261205.md').read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    files=[dict(path=p.relative_to(output).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.rglob('*')) if p.is_file()]
    value=dict(status='P5_B2_VERIFIED',tag=tag,source_commit=source,packaging_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        implementation_sha256=plan['implementation_sha256'],runtime_sha256=plan['runtime_sha256'],registry_sha256=sha(authority/'formal-registry.json'),
        source_l3_implementation_sha256=source_impl,formal_runtime_scope='TEXT_36_TWO_REPRESENTATIVES' if text_only else 'ALL_49_SIX_REPRESENTATIVES',
        deferred_formal_profiles=gate.get('deferred_profiles',[]),
        files=files,registered_mechanisms=sorted(names),qualification='A2 / Qwen3.8 W8A8 / 0.26 / TP2 exact registered profiles',
        optional_wheel_sha256=sha(optional),latest_switched=False,screenshot_service_started=False)
    save(output/'manifest.json',value)
    (output/'SHA256SUMS').write_text(''.join(x['sha256']+'  '+x['path']+'\n' for x in files)+sha(output/'manifest.json')+'  manifest.json\n',encoding='utf-8',newline='\n')
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(output).as_posix())
    result=dict(status='PACKED_AWAIT_FINAL_ZIP_INSTALL_AND_REVIEW',tag=tag,source_commit=source,zip_path=str(archive),zip_sha256=sha(archive),manifest_sha256=sha(output/'manifest.json'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('candidate','authority','admission','output','tag','gates'):p.add_argument('--'+n,required=True)
    print(json.dumps(build(**vars(p.parse_args()))))
