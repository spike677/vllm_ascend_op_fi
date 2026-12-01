"""Fetch bounded task evidence, preserving bytes and recording SHA256."""
import base64,hashlib,json,pathlib,subprocess,sys
attempt=sys.argv[1]
if not attempt.isalnum():raise ValueError('attempt')
program="""import pathlib,json,base64,hashlib
p=pathlib.Path('/home/dcat-historical-three-20261130')/ATTEMPT
out={}
for n in ['device-preflight.json','source-manifest.json','source/probe.py','source/review.py','source/native_backend.cpp','source/backend_control.py','build.json','build.log','launch.json','exit.json','controller.log','process.log','evidence/report.json']:
 f=p/n
 if f.exists():
  assert f.stat().st_size<8*1024*1024
  out[n]=base64.b64encode(f.read_bytes()).decode()
model=pathlib.Path('/home/models/Eco-Tech/Qwen3.8-27B-w8a8')
ident={f.name:{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in model.iterdir() if f.name in ('config.json','quant_model_description.json') or f.name.endswith('.safetensors.index.json')}
out['model-identity.json']=base64.b64encode(json.dumps({'path':str(model),'files':ident},indent=2).encode()).decode()
print(json.dumps(out))
""".replace('ATTEMPT',repr(attempt))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=program,text=True,capture_output=True);r.check_returncode()
data=json.loads(r.stdout);root=pathlib.Path(__file__).parent/'evidence'/attempt;root.mkdir(parents=True,exist_ok=True)
manifest={}
for n,b in data.items():
 raw=base64.b64decode(b);target=root/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
 manifest[n]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
(root/'fetch-manifest.json').write_text(json.dumps(manifest,indent=2))
expected=json.loads((root/'source-manifest.json').read_text())
for name,digest in expected.items():
    assert manifest['source/'+name]['sha256']==digest,'SOURCE_SNAPSHOT_HASH_MISMATCH'
if 'evidence/report.json' in data:
 report=json.loads((root/'evidence/report.json').read_text())
 print(json.dumps({'status':report['status'],'error':report.get('error'),'stages':[x['stage'] for x in report['runs']],'answers':None if '--brief' in sys.argv else [[o['text'] for o in x['outputs']] for x in report['runs']],'ranks':report.get('install'),'capture_gate':report.get('capture_gate'),'observer_transparent':report.get('observer_transparent')},indent=2))
else:print(json.dumps({'files':list(data)}))
