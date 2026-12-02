"""Read-only host evidence. Worker receipts supply each profile's actual range."""
import argparse,base64,hashlib,json,subprocess
from pathlib import Path

def capture(output):
    remote = """import base64,hashlib,json,subprocess
from pathlib import Path
commands=[['npu-smi','info'],['npu-smi','info','-t','board','-i','2'],['npu-smi','info','-t','board','-i','5']]
raw={};boards={}
for index,cmd in enumerate(commands):
 p=subprocess.run(cmd,capture_output=True);p.check_returncode();name='npu-smi-'+str(index)+'.txt';raw[name]=p.stdout+p.stderr
 if index:
  fields={line.split(':',1)[0].strip():line.split(':',1)[1].strip() for line in p.stdout.decode().splitlines() if ':' in line}
  boards[str(cmd[-1])]=dict(driver=fields['Software Version'],firmware=fields['Firmware Version'],product=fields['Product Name'])
model=Path('/home/models/Eco-Tech/Qwen3.8-27B-w8a8')
model_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [model/'config.json',model/'quant_model_description.json',*sorted(model.glob('*.safetensors.index.json'))]}
image='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
code="import importlib.metadata as m,json;from pathlib import Path;print(json.dumps(dict(versions={x:m.version(x) for x in ['torch','torch-npu','vllm','vllm-ascend']},cann={str(p):p.read_text() for p in [Path('/usr/local/Ascend/cann/ascend_toolkit_install.info'),Path('/usr/local/Ascend/cann/aarch64-linux/ascend_toolkit_install.info'),Path('/usr/local/Ascend/cann/version.cfg')] if p.is_file()})))"
p=subprocess.run(['docker','run','--rm','--runtime','runc','--network','none','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python',image,'-c',code],capture_output=True)
if p.returncode:raise RuntimeError(p.stderr.decode())
software=json.loads(p.stdout)
assert software['cann'], 'CANN_METADATA_REQUIRED'
raw['software.json']=p.stdout
print(json.dumps(dict(schema='dcat.release.environment.v1',cards=boards,image_digest=image,software=software,model_files=model_files,tp=2,eager=True,profile_range_source='actual Worker identity in every acceptance receipt',raw={name:base64.b64encode(value).decode() for name,value in raw.items()})))
"""
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
    if r.returncode: raise RuntimeError(r.stdout+r.stderr)
    record=json.loads(r.stdout);output.mkdir(parents=True,exist_ok=False);refs={}
    for name,value in record.pop('raw').items():
        raw=base64.b64decode(value);(output/name).write_bytes(raw);refs[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    record['originals']=refs
    (output/'environment.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(path=str(output/'environment.json'),cards=record['cards'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);capture(p.parse_args().output)
