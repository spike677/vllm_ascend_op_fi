"""Build installed-only formal-admission windows after fresh L3 is compiled."""
import argparse,hashlib,io,json,tarfile
from pathlib import Path
from prepare_registration import prepare as prepare_cycles
from prepare_row14 import launch


def prepare(base,plan,registry,profile,output):
    registry=Path(registry);document=json.loads(registry.read_bytes());planned=json.loads(Path(plan).read_bytes())
    names=[r['mechanism'] for r in planned['items'] if r['profile']==profile]
    if not names or document['implementation_sha256']!=planned['implementation_sha256']:
        raise ValueError('CURRENT_FORMAL_PROFILE_REQUIRED')
    if {r['l3']['mechanism'] for r in document['records']}!={r['mechanism'] for r in planned['items']}:
        raise ValueError('EXACT_NEW_FORMAL_REGISTRATION_REQUIRED')
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    validate(document)
    output=Path(output)
    before=prepare_cycles(base,plan,names,str(output)+'-cycle-input')
    with tarfile.open(Path(str(output)+'-cycle-input')/'input.tar.gz') as tf:
        files={m.name:tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    files.pop('manifest.json');files['formal-registry.json']=registry.read_bytes()
    controller=files['window.py'].decode()
    replacements={
        'registration_fixture.RegistrationFixture':'demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension',
        "config=dict(mode='PRODUCT_ACCEPTANCE_ONLY',":"config=dict(mode='PRODUCT_REGISTERED',",
        'export PYTHONPATH=/opt/dcat-r2:/release/validation:${PYTHONPATH:-}':'export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}',
        "DCAT_V2_KV_PAGE_PROBE='1'":"DCAT_DEPLOYMENT_POLICY='/startup-policy.json',DCAT_DEPLOYMENT_POLICY_SHA256=policy_sha,DCAT_V2_KV_PAGE_PROBE='1'"}
    for old,new in replacements.items():
        if old not in controller:raise ValueError('ADMISSION_TEMPLATE_CHANGED:'+old)
        controller=controller.replace(old,new)
    files['window.py']=controller.encode()
    # No test authority or observation plugin is on the Worker import path.
    for name in list(files):
        if name.startswith('validation/'):del files[name]
    for name in ('admission_demo.py','demo.py','special_demo.py','business_endpoint.py'):
        files[name]=Path(__file__).with_name(name).read_bytes()
    # The controller calls one wrapper per mechanism. All 49 have an entry
    # check; selected representatives also exercise the installed CLI/HTTP.
    files['ordinary_demo.py']=files.pop('demo.py')
    files['profile_demo.py']=files.pop('special_demo.py')
    files['demo.py']=files['special_demo.py']=files.pop('admission_demo.py')
    job=json.loads(files['job.json']);job['formal_admission']=True
    # Stage 5 keeps the exact qualification profiles. Stage 6 separately
    # demonstrates larger service capacity without rewriting those records.
    params=job['deployment_parameters']
    old="'--max-num-batched-tokens',"+repr(str(params['max_num_batched_tokens']))+",'--max-model-len',"+repr(str(params['max_model_len']))
    new="'--max-num-batched-tokens','8192','--max-model-len','8192'"
    if old not in controller:raise ValueError('FORMAL_LARGE_CONFIG_TEMPLATE_CHANGED')
    controller=controller.replace(old,new)
    files['window.py']=controller.encode()
    job['qualified_deployment_parameters']=dict(params)
    job['deployment_parameters']=dict(params,max_model_len=8192,max_num_batched_tokens=8192)
    job['large_configuration_smoke']=True
    job['formal_registry_sha256']=hashlib.sha256(registry.read_bytes()).hexdigest()
    # The acceptance-only validation tree has been removed. Pin the actual
    # formal control scripts instead of retaining its obsolete tool digest.
    job['tool_manifest_sha256']=hashlib.sha256(json.dumps({n:hashlib.sha256(b).hexdigest()
        for n,b in sorted(files.items()) if n.endswith('.py')},sort_keys=True).encode()).hexdigest()
    files['job.json']=(json.dumps(job,indent=2)+'\n').encode()
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
    files['manifest.json']=(json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()},indent=2)+'\n').encode()
    output.mkdir(parents=True,exist_ok=False)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for n,b in files.items():
            info=tarfile.TarInfo(n);info.size=len(b);tf.addfile(info,io.BytesIO(b))
    result=dict(before,status='PREPARED_FORMAL_ADMISSION',kind='admission',
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),formal_registry_sha256=job['formal_registry_sha256'],test_authority=False)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--launch',action='store_true')
    for n in ('base','plan','registry','profile'):p.add_argument('--'+n)
    a=vars(p.parse_args());go=a.pop('launch');print(json.dumps(launch(a['output']) if go else prepare(**a)))
