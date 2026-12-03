"""CPU-only inspection of the pinned completion API; no model/device load."""
import base64,json,subprocess
from pathlib import Path

IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
code='''import hashlib,inspect,json
from pathlib import Path
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
names=('prompt_logprobs','return_token_ids','return_tokens_as_token_ids','echo','stream')
assert all(n in CompletionRequest.model_fields for n in names)
request=CompletionRequest(model='acceptance',prompt=[1,2,3,4],max_tokens=1,min_tokens=1,
    temperature=0,seed=42,prompt_logprobs=1,return_token_ids=True,stream=False)
files={}
protocol=Path(inspect.getsourcefile(CompletionRequest))
for p in (protocol,protocol.with_name('serving.py')):
 lines=p.read_text().splitlines()
 files[str(p)]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    excerpts=[dict(line=i+1,text=line) for i,line in enumerate(lines) if 'prompt_logprobs' in line or 'return_token_ids' in line])
print('AUDIT_JSON='+json.dumps(dict(schema='dcat.completion.contract.v1',status='SUPPORTED',
    fields={n:str(CompletionRequest.model_fields[n].annotation) for n in names},
    accepted_request=request.model_dump(include={'model','prompt','max_tokens','min_tokens','temperature','seed','prompt_logprobs','return_token_ids','stream'}),
    files=files,model_loaded=False,npu_used=False)))
'''
if __name__=='__main__':
    args=['docker','run','--rm','--runtime','runc','--network','none','-i',
        '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
        '-e','LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common',
        '-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-e','VLLM_PLUGINS=',
        '--entrypoint','bash',IMAGE,'-c','source /usr/local/Ascend/cann/set_env.sh; exec python -']
    remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
    if r.returncode:raise RuntimeError((r.stdout+r.stderr)[-3000:])
    line=next(x for x in r.stdout.splitlines() if x.startswith('AUDIT_JSON='))
    out=json.loads(line.removeprefix('AUDIT_JSON='));out['image']=IMAGE
    target=Path(__file__).with_name('prompt-logprobs-contract-audit.json')
    with target.open('x',encoding='utf8') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=out['status'],path=str(target),model_loaded=False)))
