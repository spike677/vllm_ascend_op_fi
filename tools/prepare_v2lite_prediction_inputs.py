"""Read only the authorized model metadata; never load or alter model weights."""
import base64
import hashlib
import json
from pathlib import Path
from prepare_ca66_v1_no_device import remote, ROOT

def main():
    code='''from pathlib import Path
import json,hashlib,base64
p=Path('/home/haoran/models/DeepSeek-V2-Lite-W8A8')
r=dict(model_path=str(p),exists=p.is_dir(),files=[])
if p.is_dir():
 for f in sorted(p.iterdir()):
  if f.is_file():r['files'].append(dict(name=f.name,size=f.stat().st_size))
 r['metadata']={}
 for name in ('config.json','quant_model_description.json','model.safetensors.index.json'):
  f=p/name
  if f.is_file():
   assert f.stat().st_size<16*1024*1024,'METADATA_SIZE_LIMIT'
   b=f.read_bytes();r['metadata'][name]=dict(sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode())
print(json.dumps(r))
'''
    result=json.loads(remote(code));out=ROOT/'.codex-tmp/v2lite-prediction-20261211'
    out.mkdir(exist_ok=True)
    for name,value in result.get('metadata',{}).items():
        raw=base64.b64decode(value.pop('data'));assert hashlib.sha256(raw).hexdigest()==value['sha256']
        target=out/name
        if target.exists():assert target.read_bytes()==raw,'PREDICTION_INPUT_CHANGED'
        else:target.write_bytes(raw)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
