"""Read-only source extraction; compare every byte with the frozen inventory."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

WANTED={
    'vllm':['model_executor/models/qwen3_5.py','model_executor/models/qwen3_next.py',
            'model_executor/layers/activation.py','model_executor/layers/vocab_parallel_embedding.py',
            'distributed/communication_op.py','distributed/parallel_state.py'],
    'vllm_ascend':['ops/layernorm.py','ops/linear.py','attention/attention_v1.py',
                   'patch/worker/patch_qwen3_5.py'],
}


def collect(container,inventory,output):
    code='''import importlib.util,json,base64
from pathlib import Path
out={}
for pkg,names in WANTED.items():
 root=Path(next(iter(importlib.util.find_spec(pkg).submodule_search_locations)))
 for name in names:
  path=root/name
  if path.is_file():out[pkg+"/"+name]=base64.b64encode(path.read_bytes()).decode()
print(json.dumps(out))
'''
    code='WANTED='+repr(WANTED)+'\n'+code
    remote="import subprocess\nr=subprocess.run(['docker','exec','-i',"+repr(container)+",'python','-c',"+repr(code)+"],capture_output=True)\nprint(r.stdout.decode())\nraise SystemExit(r.returncode)\n"
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    p.check_returncode(); rows=json.loads(p.stdout)
    expected=json.loads(Path(inventory).read_bytes())['files']
    checked={}
    for name,value in rows.items():
        raw=base64.b64decode(value);sha=hashlib.sha256(raw).hexdigest();pkg,relative=name.split('/',1)
        if expected.get(pkg,{}).get(relative)!=sha:raise ValueError('FROZEN_FRAMEWORK_SOURCE_CHANGED:'+name)
        checked[name]=raw
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for name,raw in checked.items():
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() and p.read_bytes()!=raw:raise ValueError('EXISTING_SOURCE_DIFFERENT:'+name)
        p.write_bytes(raw)
    result=dict(status='MATCHED_FROZEN_FRAMEWORK_INVENTORY',files=len(checked),
                no_framework_imported=True,source='READ_ONLY_CONTAINER_FILES',
                inventory_sha256=hashlib.sha256(Path(inventory).read_bytes()).hexdigest())
    (output/'review-source-record.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('container','inventory','output'):p.add_argument('--'+k,required=True)
    print(json.dumps(collect(**vars(p.parse_args()))))
