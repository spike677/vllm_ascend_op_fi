"""CPU-only checks in the pinned image; source identities accompany every run."""
import base64, io, json, subprocess, hashlib, tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
paths=[]
for folder in ['src','fault_injection','tools','tests/worker_extension','experiments/worker_core_v11_20261118']:
    paths.extend(p for p in (REPO/folder).rglob('*.py') if '__pycache__' not in p.parts)
paths.extend(HERE.glob('*.py'));paths.extend(HERE.glob('*.cpp'))
files={p.relative_to(REPO).as_posix():p.read_bytes() for p in paths}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tf:
    for name,raw in files.items():
        i=tarfile.TarInfo(name);i.size=len(raw);tf.addfile(i,io.BytesIO(raw))
modules=['test_external_generation_range','test_external_provider','test_external_control','test_external_sampling','test_external_vision','test_product_mode','test_product_automatic','test_product_control_refusal','test_product_rejection_recovery','test_product_host_safety','test_product_scope','test_row38_math','test_row38_site','test_kv_quant','test_kv_provider','test_kv_misdirect','test_native_quant','test_kv_byte_audit','test_kv_effect_evidence']
code='''import base64,pathlib,sys,unittest,tarfile,io,json
root=pathlib.Path('/tmp/rows-cpu');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
for name in ['', 'src','tests/worker_extension','experiments/worker_core_v11_20261118','experiments/blue_rows14_40_38_20261201']:sys.path.insert(0,str(root/name))
import row38_product,kv_rows_product
r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(MODULES))
print('CPU_RESULT='+json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped))))
raise SystemExit(not r.wasSuccessful())
'''.replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode())).replace('MODULES',repr(modules))
args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
v=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
(HERE/'cpu-range.json').write_text(json.dumps(dict(exit_code=v.returncode,modules=modules,output=v.stdout+v.stderr,files={p:hashlib.sha256(b).hexdigest() for p,b in files.items()}),indent=2)+'\n',encoding='utf-8',newline='\n')
print(v.stdout+v.stderr);raise SystemExit(v.returncode)
