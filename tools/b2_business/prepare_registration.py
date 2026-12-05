"""Package exact-profile final cycles. Preparation is not permission to launch."""
import argparse,base64,hashlib,io,json,sys,tarfile
from pathlib import Path
from prepare_row14 import ROOT,launch


def prepare(base,plan,mechanisms,output):
    base,plan,output=map(Path,(base,plan,output))
    execution=json.loads(plan.read_bytes());by_name={r['mechanism']:r for r in execution['items']}
    if not mechanisms or len(mechanisms)!=len(set(mechanisms)) or not set(mechanisms)<=by_name.keys():
        raise ValueError('EXPLICIT_PLANNED_MECHANISMS_REQUIRED')
    items=[by_name[n] for n in mechanisms]
    profiles={r['profile'] for r in items}
    if len(profiles)!=1:raise ValueError('SINGLE_EXACT_PROFILE_REQUIRED')
    profile=profiles.pop()
    kinds={'text_1024_tokens4':'registration','text_1024_batch8_tokens4':'batch',
        'text_8192_tokens4':'8k','vision_deterministic_64_tokens4':'visual','text_1024_tokens16':'communication'}
    if profile not in kinds:raise ValueError('EXPLICIT_PROFILE_REQUIRED')
    params=items[0]['required_deployment_parameters']
    if any(r['required_deployment_parameters']!=params for r in items):raise ValueError('DEPLOYMENT_PARAMETER_MISMATCH')
    before=json.loads((base/'prepare.json').read_bytes());raw=(base/'input.tar.gz').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=before['archive_sha256']:raise ValueError('INPUT_ARCHIVE_SHA')
    if before['implementation_sha256']!=execution['implementation_sha256']:raise ValueError('PLAN_CANDIDATE_CHANGED')
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:files={m.name:tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    original=json.loads(files.pop('manifest.json'))
    if any(hashlib.sha256(b).hexdigest()!=original[n]['sha256'] for n,b in files.items()):raise ValueError('SOURCE_FILE_SHA')
    for p in (ROOT/'tools').rglob('*.py'):
        if '.codex-tmp' in p.parts:continue
        files['validation/'+str(p.relative_to(ROOT)).replace('\\','/')]=p.read_bytes()
    for name in ('effect_raw_control.py','service_profile_plan.py','batch_service.py'):
        files['validation/'+name]=(ROOT/'experiments/q38_a2_full_20261201'/name).read_bytes()
    # KV evidence checks import the established non-target-byte reviewer at
    # call time. Ship its original bytes; repository imports are unavailable
    # in the installed-only host and must not be an implicit dependency.
    kv='experiments/blue_rows14_40_38_20261201/'
    files['validation/experiments/__init__.py']=b''
    files['validation/'+kv+'__init__.py']=b''
    files['validation/'+kv+'review_kv.py']=(ROOT/kv/'review_kv.py').read_bytes()
    files['validation/kv_effect_evidence.py']=(ROOT/kv/'kv_effect_evidence.py').read_bytes()
    files['validation/row38_product.py']=(ROOT/kv/'row38_product.py').read_bytes()
    files['validation/product_http_probe.py']=(ROOT/'experiments/worker_core_v11_20261118/product_http_probe.py').read_bytes()
    files['validation/registration_fixture.py']=Path(__file__).with_name('registration_fixture.py').read_bytes()
    files['validation/b2_fixture.py']=Path(__file__).with_name('b2_fixture.py').read_bytes()
    files['demo.py']=files['special_demo.py']=Path(__file__).with_name('registration_window_test.py').read_bytes()
    if profile=='vision_deterministic_64_tokens4':
        sys.path.insert(0,str(ROOT))
        from tools.effect_visual_runner import fixture_images
        images,identities=fixture_images()
        files['validation/tools/visual-fixtures.json']=(json.dumps(dict(images=images,identities=identities),indent=2)+'\n').encode()
        files['image.png']=base64.b64decode(images[0].split(',',1)[1])
    if profile=='text_8192_tokens4':
        # Reuse only the exact workload from the already verified historical
        # chain, never its outcomes. The new instance supplies all results.
        proof=json.loads((ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b2-prior-originals-preflight-20261204.json').read_bytes())
        item=next(r for r in proof['items'] if r['mechanism']==mechanisms[0])
        prior=Path(item['path']);raw=prior.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('PRIOR_RECORD_CHANGED')
        record=json.loads(raw);chainref=record['release_chain'];chainpath=prior.parent/chainref['path']
        raw=chainpath.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=chainref['sha256']:raise ValueError('PRIOR_CHAIN_CHANGED')
        cycle_ref=json.loads(raw)['final_cycle'];raw=(prior.parent/cycle_ref['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=cycle_ref['sha256']:raise ValueError('PRIOR_WORKLOAD_CHANGED')
        files['long-questions.json']=(json.dumps(json.loads(raw)['questions'],indent=2)+'\n').encode()
        files['long-prompt.json']=(ROOT/'releases/blue-q38-a2-v1-p5-b1-20261204-r3/demo/long-prompt.json').read_bytes()
        files['workload-provenance.json']=(json.dumps(dict(record=item,chain=chainref,cycle=cycle_ref,results_reused=False),indent=2)+'\n').encode()
    job=json.loads(files['job.json']);job.update(kind=kinds[profile],profile=profile,mechanisms=mechanisms,
        demos=[dict(row=i,mechanism=n) for i,n in enumerate(mechanisms)],deployment_parameters=dict(params,tp=2))
    job['tool_manifest_sha256']=hashlib.sha256(json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items()) if n.startswith('validation/')},sort_keys=True).encode()).hexdigest()
    controller=files['window.py'].decode()
    marker="        for item in job['demos']:\n"
    if "(root/'stop-items').exists()" not in controller:
        if marker not in controller:raise ValueError('ITEM_BOUNDARY_TEMPLATE_CHANGED')
        controller=controller.replace(marker,marker+"            if (root/'stop-items').exists():raise ValueError('EXECUTOR_STOP_AT_ITEM_BOUNDARY')\n")
    before_command="'--max-num-batched-tokens','8192','--max-model-len','8192'"
    if before_command not in controller:raise ValueError('EXACT_STARTUP_TEMPLATE_CHANGED')
    controller=controller.replace(before_command,"'--max-num-batched-tokens',"+repr(str(params['max_num_batched_tokens']))+",'--max-model-len',"+repr(str(params['max_model_len'])))
    controller=controller.replace('b2_fixture.B2FixtureExtension','registration_fixture.RegistrationFixture')
    if profile=='text_1024_tokens16':
        binary='native/libblue_hccl_quant.so';sha=hashlib.sha256(files[binary]).hexdigest()
        marker='        for k,v in env.items():'
        if marker not in controller:raise ValueError('NATIVE_STARTUP_TEMPLATE_CHANGED')
        controller=controller.replace(marker,"        env.update(BLUE_NATIVE_LIBRARY='/release/native/libblue_hccl_quant.so',BLUE_NATIVE_SHA256="+repr(sha)+",LD_PRELOAD='/release/native/libhccl_observe.so:/release/native/libblue_hccl_quant.so')\n"+marker)
    files['window.py']=controller.encode();files['job.json']=(json.dumps(job,indent=2)+'\n').encode()
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
    files['manifest.json']=(json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()},indent=2)+'\n').encode()
    output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for n,b in files.items():
            info=tarfile.TarInfo(n);info.size=len(b);tf.addfile(info,io.BytesIO(b))
    result=dict(before,status='PREPARED_WAIT_ALL_STAGE4',kind='registration',profile=profile,mechanisms=mechanisms,
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),wheels_unchanged=True)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def launch_checked(output,stage4_review):
    review=json.loads(Path(stage4_review).read_bytes());prepared=json.loads((Path(output)/'prepare.json').read_bytes())
    if review.get('status')!='ALL_STAGE4_PATHS_VERIFIED' or review.get('implementation_sha256')!=prepared['implementation_sha256']:
        raise ValueError('ALL_STAGE4_CURRENT_IDENTITY_REQUIRED')
    # Review file must contain the per-window original refs, not only a flag.
    for case in ('row14','text','batch','8k','visual','communication'):
        ref=review['reviews'][case];path=Path(ref['path'])
        expected='PASSED' if case=='row14' else 'PASSED_SHARED_PATHS'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256'] or json.loads(path.read_bytes())['status']!=expected:
            raise ValueError('STAGE4_REVIEW_SHA_OR_RESULT_INVALID:'+case)
    return launch(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base');p.add_argument('--plan');p.add_argument('--mechanisms',nargs='+')
    p.add_argument('--output',required=True);p.add_argument('--stage4-review');p.add_argument('--launch',action='store_true')
    a=p.parse_args();print(json.dumps(launch_checked(a.output,a.stage4_review) if a.launch else prepare(a.base,a.plan,a.mechanisms,a.output)))
