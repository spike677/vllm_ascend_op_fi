"""Isolated installed-only host imports and exact profile launch validation."""
import argparse,hashlib,json,subprocess,sys,tarfile,tempfile,zipfile
from pathlib import Path


def check(packages,output):
    checked=[];expected_wheels=None
    for package in map(Path,packages):
        proof=json.loads((package/'prepare.json').read_bytes());archive=(package/'input.tar.gz').read_bytes()
        if hashlib.sha256(archive).hexdigest()!=proof['archive_sha256']:raise ValueError('ARCHIVE_SHA')
        with tempfile.TemporaryDirectory(prefix='b2-registration-') as temp:
            root=Path(temp);source=root/'source';installed=root/'installed'
            with tarfile.open(package/'input.tar.gz') as tf:tf.extractall(source,filter='data')
            manifest=json.loads((source/'manifest.json').read_bytes())
            for name,row in manifest.items():
                p=source/name
                if not p.resolve().is_relative_to(source.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                    raise ValueError('FILE_SHA:'+name)
            wheels={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source/'wheels').glob('*.whl')}
            if expected_wheels is None:expected_wheels=wheels
            if wheels!=expected_wheels:raise ValueError('PROFILE_WHEEL_DIFFERENCE')
            for wheel in (source/'wheels').glob('*.whl'):
                with zipfile.ZipFile(wheel) as z:z.extractall(installed)
            command=(source/'window.py').read_text();job=json.loads((source/'job.json').read_bytes());params=job['deployment_parameters']
            exact="'--max-num-batched-tokens',"+repr(str(params['max_num_batched_tokens']))+",'--max-model-len',"+repr(str(params['max_model_len']))
            if exact not in command:raise ValueError('EXACT_PROFILE_LAUNCH_PARAMETERS')
            if 'external.row38_hccl_int8' in job['mechanisms']:
                if "BLUE_NATIVE_LIBRARY='/release/native/libblue_hccl_quant.so'" not in command:raise ValueError('HCCL_PRELOAD_MISSING')
                if hashlib.sha256((source/'native/libblue_hccl_quant.so').read_bytes()).hexdigest() not in command:raise ValueError('HCCL_SHA_MISSING')
            script='''import sys,json,pathlib
sys.path[:0]=[INSTALLED,VALIDATION]
import dcatpfi_tools.serving_config,tools.effect_persistent_runner,tools.effect_text_runner,tools.effect_visual_runner,tools.effect_communication_runner
import tools.b2_business.registration_profiles as profiles
from tools.effect_raw import canonical
source=pathlib.Path(SOURCE);profile=PROFILE
if any(n.startswith(('external.row14_','external.row40_')) for n in MECHANISMS):
 from row38_product import RowsExtension
 assert callable(RowsExtension.rows_control)
 from tools.effect_kv import row_evidence
 from experiments.blue_rows14_40_38_20261201.review_kv import non_target_proven
 try:row_evidence({},0,'cpu-no-evidence')
 except ValueError as e:assert str(e)=='KV_EFFECT_FULL_ATTENTION_SITES_UNPROVEN'
 else:raise AssertionError('EMPTY_KV_EVIDENCE_MUST_REFUSE')
 assert not non_target_proven({})
 digest='a'*64
 assert non_target_proven(dict(non_target_before=digest,non_target_after=digest,value_cache_before=digest,value_cache_after=digest))
if profile=='vision_deterministic_64_tokens4':
 images,ids=tools.effect_visual_runner.fixture_images()
 assert len(images)==len(ids)==3
if profile in ('text_1024_batch8_tokens4','text_8192_tokens4'):
 p=profiles.plan(None,profile,source)
 assert len(p['questions']['questions'])==8 and p['questions']['generation_tokens']==4
assert 'torch' not in sys.modules and 'PIL' not in sys.modules
origins={n:str(pathlib.Path(m.__file__).resolve()) for n,m in sys.modules.items() if n.split('.')[0] in ('demoncat','fault_injection','dcatpfi_tools') and getattr(m,'__file__',None)}
assert origins and all(pathlib.Path(p).is_relative_to(pathlib.Path(INSTALLED)) for p in origins.values())
print(json.dumps(dict(status='PASSED',product_module_origins=origins,torch_loaded=False,pillow_loaded=False)))
'''
            for name,value in dict(INSTALLED=str(installed),VALIDATION=str(source/'validation'),SOURCE=str(source),PROFILE=job['profile'],MECHANISMS=job['mechanisms']).items():script=script.replace(name,repr(value))
            proc=subprocess.run([sys.executable,'-I','-S','-c',script],capture_output=True,text=True)
            if proc.returncode:raise ValueError('HOST_IMPORT_FAILED:'+proc.stderr)
            checked.append(dict(profile=job['profile'],mechanisms=job['mechanisms'],package=str(package),archive_sha256=proof['archive_sha256'],
                deployment_parameters=params,isolated_import=json.loads(proc.stdout),status='PASSED'))
    result=dict(status='PASSED',items=checked,identical_wheels=expected_wheels,qualification_granted=False)
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    return dict(status=result['status'],profiles=len(checked))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packages',nargs='+',required=True);p.add_argument('--output',required=True)
    print(json.dumps(check(**vars(p.parse_args()))))
