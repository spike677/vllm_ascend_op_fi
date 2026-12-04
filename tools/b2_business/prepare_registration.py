"""Package exact-profile final cycles. Preparation is not permission to launch."""
import argparse,hashlib,io,json,tarfile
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
    if profile!='text_1024_tokens4':raise ValueError('PROFILE_SPECIFIC_PACKAGING_PENDING')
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
    for name in ('effect_raw_control.py','service_profile_plan.py'):
        files['validation/'+name]=(ROOT/'experiments/q38_a2_full_20261201'/name).read_bytes()
    files['validation/product_http_probe.py']=(ROOT/'experiments/worker_core_v11_20261118/product_http_probe.py').read_bytes()
    files['validation/registration_fixture.py']=Path(__file__).with_name('registration_fixture.py').read_bytes()
    files['demo.py']=Path(__file__).with_name('registration_window_test.py').read_bytes()
    job=json.loads(files['job.json']);job.update(kind='registration',profile=profile,mechanisms=mechanisms,
        demos=[dict(row=i,mechanism=n) for i,n in enumerate(mechanisms)],deployment_parameters=dict(params,tp=2))
    job['tool_manifest_sha256']=hashlib.sha256(json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items()) if n.startswith('validation/')},sort_keys=True).encode()).hexdigest()
    controller=files['window.py'].decode()
    before_command="'--max-num-batched-tokens','8192','--max-model-len','8192'"
    if before_command not in controller:raise ValueError('EXACT_STARTUP_TEMPLATE_CHANGED')
    controller=controller.replace(before_command,"'--max-num-batched-tokens','1024','--max-model-len','1024'")
    controller=controller.replace('b2_fixture.B2FixtureExtension','registration_fixture.RegistrationFixture')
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
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256'] or json.loads(path.read_bytes())['status']!='PASSED':
            raise ValueError('STAGE4_REVIEW_SHA_OR_RESULT_INVALID:'+case)
    return launch(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base');p.add_argument('--plan');p.add_argument('--mechanisms',nargs='+')
    p.add_argument('--output',required=True);p.add_argument('--stage4-review');p.add_argument('--launch',action='store_true')
    a=p.parse_args();print(json.dumps(launch_checked(a.output,a.stage4_review) if a.launch else prepare(a.base,a.plan,a.mechanisms,a.output)))
