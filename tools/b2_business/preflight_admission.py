"""Check formal-window archives without importing a repository runtime or NPU."""
import argparse,configparser,hashlib,json,subprocess,sys,tarfile,tempfile,zipfile
from pathlib import Path

sha=lambda b:hashlib.sha256(b).hexdigest()

def check(packages,plan,registry,output,text_only=False):
    planned=json.loads(Path(plan).read_bytes());raw_registry=Path(registry).read_bytes()
    expected={r['mechanism']:r['profile'] for r in planned['items'] if not text_only or r['profile']=='text_1024_tokens4'};seen={};items=[];wheel_identity=None
    for package in map(Path,packages):
        proof=json.loads((package/'prepare.json').read_bytes());archive=package/'input.tar.gz'
        if sha(archive.read_bytes())!=proof['archive_sha256']:raise ValueError('FORMAL_ARCHIVE_SHA')
        with tempfile.TemporaryDirectory(prefix='b2-formal-preflight-') as temporary:
            root=Path(temporary);source=root/'source';installed=root/'installed'
            with tarfile.open(archive) as tf:tf.extractall(source,filter='data')
            manifest=json.loads((source/'manifest.json').read_bytes())
            actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
            if actual!=set(manifest)|{'manifest.json'}:raise ValueError('FORMAL_EXACT_ARCHIVE_FILES')
            for name,spec in manifest.items():
                path=(source/name).resolve()
                if not path.is_relative_to(source.resolve()) or sha(path.read_bytes())!=spec['sha256']:raise ValueError('FORMAL_FILE_SHA:'+name)
                if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
            job=json.loads((source/'job.json').read_bytes());controller=(source/'window.py').read_text()
            if not job.get('formal_admission') or job['implementation_sha256']!=planned['implementation_sha256'] or job['runtime_sha256']!=planned['runtime_sha256']:raise ValueError('FORMAL_JOB_IDENTITY')
            tool_digest=sha(json.dumps({n:sha((source/n).read_bytes()) for n in sorted(manifest) if n.endswith('.py')},sort_keys=True).encode())
            if job['tool_manifest_sha256']!=tool_digest:raise ValueError('FORMAL_TOOL_MANIFEST_CHANGED')
            if (source/'formal-registry.json').read_bytes()!=raw_registry or job['formal_registry_sha256']!=sha(raw_registry):raise ValueError('FORMAL_REGISTRY_SHA')
            if (source/'validation').exists() or any(x in controller for x in ('registration_fixture.','b2_fixture.','/release/validation')):raise ValueError('FORMAL_TEST_AUTHORITY_PRESENT')
            extension='formal_observation.FormalObservationExtension' if job.get('combined_equivalence') else 'demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension'
            if job.get('combined_equivalence'):
                if sha((source/'equivalence-expected.json').read_bytes())!=job['equivalence_expected_sha256']:raise ValueError('EQUIVALENCE_REFERENCE_SHA')
                observer=(source/'observation/formal_observation.py').read_text()
                if any(s in observer for s in ('initialize_deployment','install_load_hook','install_acceptance_permit','_dcat_suite_test_authority')):raise ValueError('OBSERVER_AUTHORITY_FORBIDDEN')
                if 'authority_for(self)' not in observer or 'optional_effect_measurement' not in observer:raise ValueError('OBSERVATION_AUTHORIZATION_REQUIRED')
            for required in ("config=dict(mode='PRODUCT_REGISTERED',",extension,"DCAT_DEPLOYMENT_POLICY='/startup-policy.json'",'DCAT_DEPLOYMENT_POLICY_SHA256=policy_sha',"'--max-num-batched-tokens','8192','--max-model-len','8192'"):
                if required not in controller:raise ValueError('FORMAL_STARTUP_MISSING:'+required)
            wheels={p.name:sha(p.read_bytes()) for p in (source/'wheels').glob('*.whl')}
            if wheel_identity is None:wheel_identity=wheels
            prefixes=('demoncat_fault39_core-','demoncat_worker_extension-','demoncatpfi-','dcatpfi_effect-')
            if len(wheels)!=4 or any(sum(name.startswith(prefix) for name in wheels)!=1 for prefix in prefixes) or wheels!=wheel_identity:raise ValueError('FORMAL_PRODUCT_AND_MEASUREMENT_WHEEL_SET')
            for wheel in (source/'wheels').glob('*.whl'):
                with zipfile.ZipFile(wheel) as z:z.extractall(installed)
            plugins=[]
            for path in installed.glob('*.dist-info/entry_points.txt'):
                config=configparser.ConfigParser();config.read(path)
                if config.has_section('vllm.general_plugins'):plugins.extend(config['vllm.general_plugins'].items())
            if ('demoncat_deployment','demoncat.runtime.vllm_ascend.worker_extension.deployment_startup:register') not in plugins:raise ValueError('FORMAL_PUBLIC_PLUGIN_MISSING')
            script='''import sys,pathlib,json
sys.path.insert(0,INSTALLED)
from dcatpfi_tools.serving_config import descriptors_for
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
validate(json.loads(pathlib.Path(REGISTRY).read_bytes()))
descriptors_for(NAMES,PROFILE)
if COMBINED:
 sys.path[:0]=[OBSERVATION,SOURCE]
 import formal_observation,formal_equivalence_demo,phase_equivalence,formal_workload
 from tools.effect_raw_observer import ModelEffectObserver
 from tools.effect_visual_runner import fixture_images
 if PROFILE=='vision_deterministic_64_tokens4':assert len(fixture_images()[0])==3
origins={n:str(pathlib.Path(m.__file__).resolve()) for n,m in sys.modules.items() if n.split('.')[0] in ('demoncat','fault_injection','dcatpfi_tools') and getattr(m,'__file__',None)}
assert origins and all(pathlib.Path(p).is_relative_to(pathlib.Path(INSTALLED)) for p in origins.values())
assert 'torch' not in sys.modules
print(json.dumps(dict(status='PASSED',product_module_origins=origins,torch_loaded=False)))
'''
            for key,value in dict(INSTALLED=str(installed),REGISTRY=str(source/'formal-registry.json'),NAMES=job['mechanisms'],PROFILE=job['profile'],COMBINED=bool(job.get('combined_equivalence')),OBSERVATION=str(source/'observation'),SOURCE=str(source)).items():script=script.replace(key,repr(value))
            proc=subprocess.run([sys.executable,'-I','-S','-c',script],capture_output=True,text=True)
            if proc.returncode:raise ValueError('FORMAL_INSTALLED_IMPORT:'+proc.stderr)
            for name in job['mechanisms']:
                if name in seen or expected.get(name)!=job['profile']:raise ValueError('FORMAL_EXACT_PROFILE_SCOPE')
                seen[name]=job['profile']
            items.append(dict(package=str(package),profile=job['profile'],mechanisms=job['mechanisms'],archive_sha256=proof['archive_sha256'],isolated_import=json.loads(proc.stdout)))
    if len(items)!=(1 if text_only else 5) or set(seen)!=set(expected) or len(seen)!=(36 if text_only else 49):raise ValueError('FORMAL_FIVE_PROFILES_49_REQUIRED')
    result=dict(status='PASSED',scope='TEXT_ONLY_HOST_MIGRATION' if text_only else 'ALL_PROFILES',items=items,registry_sha256=sha(raw_registry),identical_wheels=wheel_identity,test_authority=False,qualification_granted=False)
    Path(output).write_text(json.dumps(result,indent=2)+'\n');return dict(status='PASSED',profiles=len(items),mechanisms=len(seen))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--text-only',action='store_true');p.add_argument('--packages',nargs='+',required=True)
    for n in ('plan','registry','output'):p.add_argument('--'+n,required=True)
    print(json.dumps(check(**vars(p.parse_args()))))
