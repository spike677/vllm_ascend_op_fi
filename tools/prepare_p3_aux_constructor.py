"""S5 bounded no-device import/constructor prerequisite experiment; never blocks M1."""
import hashlib,json,subprocess
from pathlib import Path
from prepare_ca66_v1_no_device import remote,ROOT
from generate_p3_framework_read_rules import IMAGES,DOC

PROBE='''import json,traceback,sys
r=dict(devices=False,weights_loaded=False,model_constructed=False,phase='registry_import')
try:
 import vllm_ascend.models
 vllm_ascend.models.register_model()
 from vllm.model_executor.models import ModelRegistry
 r['phase']='resolve_model_class'
 cls,arch=ModelRegistry.resolve_model_cls([sys.argv[1]])
 r.update(implementation=cls.__module__+'.'+cls.__qualname__,architecture=arch)
 import inspect
 r.update(signature=str(inspect.signature(cls)),status='CLASS_RESOLVED_CONSTRUCTOR_REQUIRES_FRAMEWORK_CONTEXT')
 # A production VllmConfig, distributed group and cache context are mandatory.
 # Do not fabricate them or run the real production constructor on CPU.
except Exception as e:
 r.update(status='BLOCKED_DEPENDENCY_BEFORE_CONSTRUCTION',error=type(e).__name__+':'+str(e),traceback=traceback.format_exc())
print(json.dumps(r))
'''

def main():
    base='/home/dcat-q38-full-20261201/p3-aux-constructor-20261211'
    local=ROOT/'.codex-tmp/p3-aux-constructor-20261211';local.mkdir(parents=True,exist_ok=True)
    probe=local/'probe.py';probe.write_text(PROBE,encoding='utf8');h=hashlib.sha256(probe.read_bytes()).hexdigest()
    remote('from pathlib import Path\np=Path('+repr(base)+');p.mkdir(exist_ok=True)')
    subprocess.run(['scp',str(probe),'npu-dual:'+base+'/probe.py'],check=True,capture_output=True)
    results=[]
    for profile,arch in [('026','Qwen3_5ForConditionalGeneration'),('qwen4','Qwen4MoeForConditionalGeneration')]:
        command=['docker','run','--runtime','runc','--network','none','--read-only','--cpus','2','--memory','4g',
          '--tmpfs','/tmp:rw,size=256m','--name','dcat-p3-aux-'+profile+'-20261211',
          '-e','PYTHONDONTWRITEBYTECODE=1','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1',
          '-v',base+'/probe.py:/probe.py:ro','-v','/dev/null:/etc/ld.so.preload:ro',
          '--entrypoint','python',IMAGES[profile],'-B','-P','/probe.py',arch]
        code='import subprocess,json,pathlib,hashlib,time\np=pathlib.Path('+repr(base)+')\n'
        code+='assert hashlib.sha256((p/"probe.py").read_bytes()).hexdigest()=='+repr(h)+'\n'
        code+='cmd='+repr(command)+';start=time.monotonic()\n'
        code+='''try:
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
 out=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
except subprocess.TimeoutExpired as e:
 subprocess.run(['docker','stop','-t','5',cmd[cmd.index('--name')+1]],capture_output=True,timeout=15)
 out=dict(returncode=None,status='BOUNDED_60S_TIMEOUT',stdout=str(e.stdout),stderr=str(e.stderr))
out.update(elapsed_seconds=time.monotonic()-start,command=cmd)
print(json.dumps(out))
'''
        raw=remote(code);p=local/(profile+'.json');p.write_text(raw+'\n')
        value=json.loads(raw);parsed=None
        for line in value.get('stdout','').splitlines():
            try:
                row=json.loads(line)
                if isinstance(row,dict) and 'model_constructed' in row:parsed=row
            except ValueError:pass
        results.append(dict(image=profile,image_digest=IMAGES[profile],architecture=arch,
            receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),elapsed_seconds=value['elapsed_seconds'],
            result=parsed or dict(status=value.get('status','PROCESS_FAILED'),returncode=value['returncode']),
            devices=False,weights_loaded=False))
    result=dict(schema='p3.aux-constructor.v1',probe_sha256=h,results=results,
        status='BOUNDED_AUXILIARY_COMPLETE',nonblocking=True,qualification_granted=False)
    (DOC/'p3-aux-constructor-20261211.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))
if __name__=='__main__':main()
