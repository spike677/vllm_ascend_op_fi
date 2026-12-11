"""Start authorized P2 only after the fixed candidate's image checks pass."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]
BASE='/home/dcat-q38-full-20261201/daily-20261209'
CANDIDATE=ROOT/'.codex-tmp/contracts-candidates/daily-r1-20261209'
MANIFEST='939dec1d9c596ab7d85bcf66f581cb94b0501609a324e53f46219bbef7e4922b'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global CANDIDATE,MANIFEST
    parser=argparse.ArgumentParser();parser.add_argument('window');parser.add_argument('profile',choices=['qwen4','026'])
    parser.add_argument('--start',action='store_true');parser.add_argument('--measure',action='store_true');parser.add_argument('--names',nargs='+')
    parser.add_argument('--group',choices=['r1','variants','roles','isolated','kv_batch','weights','logits','communication','attention'],default='r1')
    parser.add_argument('--model',choices=['qwen38','qwen4','v2lite','glm'],default='qwen38')
    parser.add_argument('--prefix-cache',action='store_true');parser.add_argument('--candidate',default='p3-core-r3-20261210');args=parser.parse_args()
    if args.group=='kv_batch':
        assert args.model=='qwen38' and args.names and set(args.names)<= {'kv.key_quant.int4.head_post','kv.key_quant.int4.token_post','kv.key_quant.fp8_coarse.token_post'},'C2_KV_BATCH_EXPLICIT_SCOPE'
    from p3_model_window import select
    select(args.model,args.profile,args.names)
    assert args.candidate not in ('p3-core-r7-20261210','p3-core-r7b-20261210','p3-core-r8c-20261210'),'WITHDRAWN_CANDIDATE'
    if args.group=='weights':
        raise ValueError('DAILY_WEIGHT_SNAPSHOT_ENDPOINT_NOT_YET_WIRED: prepare physical recovery proof before opening a window')
    assert args.candidate.replace('-','').isalnum() and args.candidate==args.candidate.lower(),'CANDIDATE_NAME_INVALID'
    CANDIDATE=ROOT/'.codex-tmp/contracts-candidates'/args.candidate
    identity=json.loads((CANDIDATE/'prepare.json').read_bytes());MANIFEST=identity['source_manifest_sha256']
    assert identity['candidate']==args.candidate and sha(CANDIDATE/'input.tar.gz')==identity['archive_sha256']
    if args.names:
        if args.group in ('roles','isolated','variants','kv_batch'):
            allowed=json.loads((ROOT/'docs/v1.1-20261206/entry-audit-20261207/p3-base65-catalogue-20261210.json').read_bytes())['names']
        elif args.group in ('r1','variants'):
            from review_daily_window import NAMES
            allowed=NAMES
        else:
            sys.path[:0]=[str(CANDIDATE/'source/experiments/v11_20261206'),str(CANDIDATE/'source')]
            from daily_group_cases import names
            allowed=names(args.group)
        assert len(set(args.names))==len(args.names) and set(args.names)<=set(allowed)
    assert args.window.startswith('w') and args.window[1:].isdigit()
    assert sha(CANDIDATE/'source-manifest.json')==MANIFEST
    receipts={}
    for profile in ('026','qwen4'):
        path=CANDIDATE/('daily-install-'+profile+'-r3/check.json');r=json.loads(path.read_bytes())
        assert r['status']=='PASSED' and r['tests']==17 and r['skipped']==0 and not r['source_imports'],profile
        assert r['source_manifest_sha256']==MANIFEST
        receipts[profile]=sha(path)
    source=ROOT/'tools/p3_full_profile_control_window.py';compile(source.read_bytes(),str(source),'exec');digest=sha(source)
    measurement={p.name:sha(p) for p in sorted((ROOT/'tools/p2_measurement').glob('*.py'))} if args.measure else {}
    if args.measure:assert set(measurement)=={'b3_effect.py','b3_effect_batch.py','b3_effect_policy.py'}
    helpers={name:sha(ROOT/'tools'/name) for name in ('p3-v2lite-plan.json','p3-crossarchitecture-v3-plan.json','p3_request_originals.py','p3-request-originals.json.gz','p3-validation-originals.json.gz','p3_model_window.py','p3_model_tokenizer.py','daily_group_cases.py','daily_result_policy.py','p3_live_checks.py','p3-target-reference.json','p3_batch_diagnostic.py','p3_role_profiles.py','p3_prefix_probe.py','p3_docker_inventory.py','p3_instance_recovery.py','p3_isolated_trials.py')}
    if args.group=='isolated':
        assert args.names and set(args.names)<= {'activation.nan','activation.zero'},'ISOLATED_SCOPE'
        helpers['p3-isolated-plan.json']=sha(ROOT/'tools/p3-isolated-plan.json')
    bundle=hashlib.sha256(json.dumps(dict(controller=digest,measurement=measurement,helpers=helpers),sort_keys=True).encode()).hexdigest()
    controller=BASE+'/controller-'+bundle[:12]
    remote('import pathlib; pathlib.Path('+repr(controller)+').mkdir(parents=True,exist_ok=True)')
    subprocess.run(['scp',str(source),'npu-dual:'+controller+'/daily_window.py'],check=True,capture_output=True)
    for name in measurement:
        subprocess.run(['scp',str(ROOT/'tools/p2_measurement'/name),'npu-dual:'+controller+'/'+name],check=True,capture_output=True)
    for name in helpers:
        subprocess.run(['scp',str(ROOT/'tools'/name),'npu-dual:'+controller+'/'+name],check=True,capture_output=True)
    old=json.loads((ROOT/'.codex-tmp/contracts-candidates/ca65/no-device-026/launch.json').read_bytes())['command']
    overlay=[old[i+1] for i,v in enumerate(old[:-1]) if v=='-v' and '/usr/local/Ascend/' in old[i+1].split(':')[1] and '/driver' not in old[i+1].split(':')[1]]
    code='import pathlib,hashlib,json,subprocess,shutil; base=pathlib.Path('+repr(BASE)+'); controller=pathlib.Path('+repr(controller)+'); receipts='+repr(receipts)+'\n'
    code+='revision='+repr(args.candidate)+'\n'
    code+='''assert shutil.disk_usage('/home').free>=10*1024**3
for profile,expected in receipts.items():
 p=pathlib.Path('/home/dcat-q38-full-20261201')/(revision+'-daily-install-r3')/profile/'check.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
candidate=pathlib.Path('/home/dcat-q38-full-20261201')/(revision+'-daily-install-r3')/'candidate'
'''
    code+='assert hashlib.sha256((candidate/"source-manifest.json").read_bytes()).hexdigest()=='+repr(MANIFEST)+'\n'
    code+='assert hashlib.sha256((controller/"daily_window.py").read_bytes()).hexdigest()=='+repr(digest)+'\n'
    code+='candidate_manifest='+repr(MANIFEST)+'\n'
    code+='measurement='+repr(measurement)+'\n'
    code+='helpers='+repr(helpers)+'; group='+repr(args.group)+'\n'
    code+='''for name,expected in measurement.items():assert hashlib.sha256((controller/name).read_bytes()).hexdigest()==expected
for name,expected in helpers.items():assert hashlib.sha256((controller/name).read_bytes()).hexdigest()==expected
(controller/'helper-manifest.json').write_text(json.dumps(helpers,sort_keys=True,indent=2)+'\\n')
import sys
sys.path[:0]=[str(controller),str(candidate/'source/experiments/v11_20261206'),str(candidate/'source')]
if group not in ('r1','variants','roles','isolated','kv_batch'):
 import daily_group_cases
 assert daily_group_cases.names(group)
(controller/'measurement-manifest.json').write_text(json.dumps(measurement,sort_keys=True,indent=2)+'\\n')
if measurement:
 import sys,importlib.util
 sys.path.insert(0,str(candidate/'source'))
 spec=importlib.util.spec_from_file_location('daily_preflight',controller/'daily_window.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 Measure,observed=module.load_measurement(controller)
 assert observed==measurement
 (controller/'measurement-host-preflight.json').write_text(json.dumps(dict(status='PASSED',files=measurement,gpu_used=False))+'\\n')
'''
    code+='overlay='+repr(overlay)+'\n'
    code+='''p=base/'overlay-026.json'
if p.exists():assert json.loads(p.read_bytes())==overlay
else:p.write_text(json.dumps(overlay,indent=2)+'\\n')
result=dict(prepared=True,home_free_bytes=shutil.disk_usage('/home').free,started=False)
'''
    if args.start:
        code+='window='+repr(args.window)+'; profile='+repr(args.profile)+'; measure='+repr(args.measure)+'; names='+repr(args.names)+'; model='+repr(args.model)+'; prefix_cache='+repr(args.prefix_cache)+'\n'
        code+='''assert not (base/window).exists(),'WINDOW_EXISTS'
with (controller/(window+'-controller.log')).open('x') as log:
 child=subprocess.Popen(['python3',str(controller/'daily_window.py'),window,profile,'measure' if measure else 'plain',','.join(names) if names else '',group,revision,candidate_manifest,model,'prefix' if prefix_cache else 'no-prefix'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result.update(started=True,controller_pid=child.pid,window=window,profile=profile,measure_validation4=measure,group=group,candidate=revision,model=model,prefix_caching=prefix_cache)
'''
    code+='result.update(controller_sha256='+repr(digest)+',source_manifest_sha256='+repr(MANIFEST)+')\n'
    code+='(controller/'+repr(args.window+'-launch.json')+').write_text(json.dumps(result,indent=2)+"\\n");print(json.dumps(result))'
    result=json.loads(remote(code));local=ROOT/'.codex-tmp/daily-20261209';local.mkdir(exist_ok=True)
    (local/(args.window+'-launch.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
