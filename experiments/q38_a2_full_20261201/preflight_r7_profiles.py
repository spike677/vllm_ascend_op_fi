"""No-device launcher/probe execution, stopped immediately before model Popen.

This checks six actual startup paths. It never claims model or NPU acceptance.
"""
import argparse,base64,hashlib,io,json,subprocess,tarfile,time
from pathlib import Path

CHILD=r'''
import inspect,json,os,runpy,subprocess,sys
from pathlib import Path
class BeforeModel(BaseException):pass
original=subprocess.Popen
captured={}
def intercept(command,*a,**kw):
 if isinstance(command,list) and 'vllm.entrypoints.openai.api_server' in command:
  captured.update(command=command,report=inspect.currentframe().f_back.f_locals.get('report',{}))
  raise BeforeModel()
 return original(command,*a,**kw)
subprocess.Popen=intercept
command=json.loads(sys.argv[1]);entry=next(i for i,x in enumerate(command) if x.endswith('.py'));sys.argv=command[entry:]
try:runpy.run_path(sys.argv[0],run_name='__main__')
except BeforeModel:pass
except SystemExit:
 if not captured:raise
else:raise RuntimeError('PROBE_DID_NOT_REACH_MODEL_LAUNCH')
if not captured:raise RuntimeError('MODEL_COMMAND_NOT_CAPTURED')
Path('/evidence/preflight-command.json').write_text(json.dumps(captured,ensure_ascii=False))
'''

INSIDE=r'''
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path[:0]=['/opt/dcat-rf','/source','/source/experiments/q38_a2_full_20261201','/source/experiments/worker_core_v11_20261118','/source/experiments/blue_rows14_40_38_20261201','/source/experiments/blue_rows28_6_8_20261201']
import launcher,formal_probe
from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require,ContextRefused
runtime=formal_probe.verify_installed_namespace()
Path('/model').mkdir()  # Empty placeholder for path validation; no weights are mounted or read.
formal_sha=hashlib.sha256(Path('/source/formal/formal-registry.json').read_bytes()).hexdigest()
results=[]
cases=[('cross_text',1024,1,4,False),('cross_batch',1024,8,4,False),('cross_rope8k',8192,1,4,False),('cross_vision',1024,1,4,False),('cross_communication',1024,1,16,False),('cross_text',8192,4,6,True)]
for index,(case,context,seqs,tokens,large) in enumerate(cases):
 job=Path('/out')/('job'+str(index));job.mkdir()
 cfg=dict(CASE=case,IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',SOURCE='/source',MODEL='/model',CARDS='2,5',TIMEOUT_SECONDS=str(launcher.case_timeout(case)),INSTALLED_CANDIDATE='1',DCAT_FORMAL_REGISTRY_SHA=formal_sha)
 if large:cfg['DCAT_FORMAL_LARGE']='1'
 envfile=job/'job.env';envfile.write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in cfg.items()))
 launches=[]
 def no_docker(args,**kw):
  if args[:2]==['docker','run']:launches.append(args)
  elif args[:2]!=['docker','stop']:raise RuntimeError('UNEXPECTED_LAUNCHER_SUBPROCESS')
  return SimpleNamespace(returncode=0)
 with patch.object(launcher.subprocess,'run',side_effect=no_docker):launcher.execute(job)
 if len(launches)!=1:raise RuntimeError('ONE_LAUNCH_PLAN_REQUIRED')
 plan=launches[0];environment={plan[i+1].split('=',1)[0]:plan[i+1].split('=',1)[1] for i,x in enumerate(plan[:-1]) if x=='-e'}
 if '/source/src' in environment['PYTHONPATH'].split(':') or '/source/fault39/src' in environment['PYTHONPATH'].split(':'):raise RuntimeError('SOURCE_RUNTIME_PATH_NOT_REMOVED')
 if environment['DCAT_FORMAL_REGISTRY_SHA']!=formal_sha:raise RuntimeError('FORMAL_SHA_NOT_PASSED')
 script=(job/'cmd.sh').read_text()
 if script.index('formal_probe.py')>script.index('image_preflight.py'):raise RuntimeError('NAMESPACE_CHECK_NOT_BEFORE_MODEL')
 command=shlex.split(script.splitlines()[-1].removeprefix('exec '));command[0]=sys.executable
 env=dict(os.environ,**environment,TORCH_DEVICE_BACKEND_AUTOLOAD='0');env['PYTHONPATH']='/opt/dcat-rf:'+environment['PYTHONPATH']
 # This disposable CPU container owns /evidence; only rotate its private symlink.
 link=Path('/evidence')
 if link.is_symlink():link.unlink()
 elif link.exists():raise RuntimeError('PREFLIGHT_EVIDENCE_PATH_NOT_OWNED')
 link.symlink_to(job/'evidence',target_is_directory=True)
 child=subprocess.run([sys.executable,'-c',CHILD,json.dumps(command)],env=env,capture_output=True,text=True,timeout=100)
 (job/'probe.log').write_text(child.stdout+child.stderr)
 if child.returncode:raise RuntimeError('PROBE_PREFLIGHT_FAILED:'+case+':'+(child.stdout+child.stderr)[-2000:])
 captured=json.loads((job/'evidence/preflight-command.json').read_bytes());cmd=captured['command']
 for flag,value in (('--max-model-len',context),('--max-num-seqs',seqs),('--tensor-parallel-size',2)):
  if cmd[cmd.index(flag)+1]!=str(value):raise RuntimeError('PROFILE_PARAMETER_MISMATCH:'+case+':'+flag)
 images=captured['report'].get('image_identities',[])
 if case=='cross_vision' and (len(images)!=3 or any(len(x['pixel_sha256'])!=64 for x in images)):raise RuntimeError('VISUAL_THREE_IMAGE_FIXTURES_REQUIRED')
 if case=='cross_communication':
  from tools.effect_communication_runner import questions
  if questions()['generation_tokens']!=tokens:raise RuntimeError('COMMUNICATION_16_TOKEN_PLAN_REQUIRED')
 if large:
  import ast
  tree=ast.parse(Path('/source/experiments/q38_a2_full_20261201/formal_large.py').read_text())
  calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and any(k.arg=='max_tokens' and isinstance(k.value,ast.Constant) and k.value.value==6 for k in n.keywords)]
  if not calls:raise RuntimeError('LARGE_MORE_THAN_FOUR_TOKENS_REQUIRED')
 results.append(dict(case=case,large=large,status='STARTUP_PREFLIGHT_ONLY_PASSED',context=context,max_num_seqs=seqs,generation_tokens=tokens,command=cmd,images=images,formal_sha=formal_sha,model_started=False))
 # Bad fields and malformed formal SHA must fail before any model process.
 for suffix,value in [('UNKNOWN_FIELD','1'),('DCAT_FORMAL_REGISTRY_SHA','bad')]:
  bad=dict(cfg);bad[suffix]=value;envfile.write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in bad.items()))
  try:launcher.read_env(envfile)
  except (ValueError,AssertionError):pass
  else:raise RuntimeError('INVALID_JOB_ENV_ACCEPTED')
 envfile.write_text(''.join(k+'='+shlex.quote(v)+'\n' for k,v in cfg.items()))
with patch.object(formal_probe,'audit',return_value=dict(rank=0,permit_present=False)),patch('demoncat.runtime.vllm_ascend.worker_extension.formal_registration.registered_for',side_effect=lambda *a:require(False,'PRODUCT_COMBINATION_NOT_REGISTERED')):
 negative=formal_probe.negatives(SimpleNamespace(rank=0))
if len(negative['negatives'])!=3:raise RuntimeError('STRUCTURED_NEGATIVE_NOT_HANDLED')
from demoncat.runtime.vllm_ascend.worker_extension.product_errors import ProductContractRefused,product_error_reply
errors=[ProductContractRefused('PROVIDER_UNAVAILABLE'),ContextRefused('PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_REQUESTS'),ValueError('PRODUCT_PROFILE_UNKNOWN'),PermissionError('FORMAL_TRUSTED_INITIALIZER_REQUIRED'),RuntimeError('UNEXPECTED_INTERNAL_ERROR')]
negative_types=[product_error_reply(e) for e in errors]
if [r['exit_code'] for r in negative_types]!=[4,4,4,4,5]:raise RuntimeError('NEGATIVE_EXCEPTION_EXIT_MAPPING_CHANGED')
Path('/out/preflight.json').write_text(json.dumps(dict(status='SIX_STARTUP_PREFLIGHTS_PASSED',device_mapped=False,model_started=False,runtime=runtime,results=results,negative_exception_type=ContextRefused.__name__,negative_types=negative_types),ensure_ascii=False,indent=2))
'''

def run(candidate,formal_directory,output):
    from source_snapshot import source_files
    repo=Path(__file__).resolve().parents[2];files=source_files(repo)
    for p in Path(candidate).rglob('*'):
        if p.is_file():files['installed-candidate/'+p.relative_to(candidate).as_posix()]=p.read_bytes()
    files['formal/formal-registry.json']=(Path(formal_directory)/'formal-registry.json').read_bytes()
    # Only marks the tool's frozen launch branch; actual runtime identity is checked from installed bytes.
    files['implementation_manifest.json']=b'{}\n'
    files['source_manifest.json']=json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}).encode()
    files['preflight-inside.py']=('CHILD='+repr(CHILD)+'\n'+INSIDE).encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as t:
        for name,data in files.items():
            i=tarfile.TarInfo(name);i.size=len(data);t.addfile(i,io.BytesIO(data))
    code=r'''import base64,io,json,subprocess,tarfile,time
from pathlib import Path
r=Path('/home/dcat-q38-full-20261201')/('startup-preflight-'+str(time.time_ns()));r.mkdir();s=r/'source';s.mkdir();out=r/'output';out.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as t:
 for m in t.getmembers():assert m.isfile() and (s/m.name).resolve().is_relative_to(s)
 t.extractall(s)
script='python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-rf /source/installed-candidate/wheels/*.whl && python /source/preflight-inside.py'
args=['docker','run','--rm','--runtime','runc','--network','none','--cpus','2','--memory','4g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-v',str(s)+':/source:ro','-v',str(out)+':/out','--entrypoint','bash','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-c',script]
v=subprocess.run(args,capture_output=True,text=True);(out/'container.log').write_text(v.stdout+v.stderr)
print(json.dumps(dict(remote=str(r),exit_code=v.returncode,report=json.loads((out/'preflight.json').read_bytes()) if (out/'preflight.json').exists() else None,log_tail=(v.stdout+v.stderr)[-4000:])))
'''.replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode()))
    result=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
    record=json.loads(result.stdout);Path(output).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(record,ensure_ascii=False));return record['exit_code']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('candidate','formal-directory','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();raise SystemExit(run(a.candidate,a.formal_directory,a.output))
