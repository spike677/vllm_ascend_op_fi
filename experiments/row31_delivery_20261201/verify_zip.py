"""Verify the actual ZIP against the reviewed receiver baseline, with no devices."""
import base64,hashlib,io,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
zipbytes=(ROOT/'releases/blue-row31-20261201-r1/blue-row31-20261201-r1.zip').read_bytes()
buf=io.BytesIO();files={}
for folder in ('src','fault_injection'):
    for p in (ROOT/folder).rglob('*.py'):
        if '__pycache__' not in p.parts:files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
    for n,b in files.items():
        i=tarfile.TarInfo(n);i.size=len(b);t.addfile(i,io.BytesIO(b))
code="""import base64,io,json,pathlib,subprocess,sys,tarfile,zipfile,os
base=pathlib.Path('/tmp/receiver');base.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(@@TAR@@)),mode='r:gz') as t:t.extractall(base)
root=pathlib.Path('/tmp/delivery');root.mkdir()
with zipfile.ZipFile(io.BytesIO(base64.b64decode(@@ZIP@@))) as z:z.extractall(root)
env=dict(os.environ,PYTHONPATH=str(base/'src')+':'+str(base))
r=subprocess.run([sys.executable,str(root/'tools/preflight.py'),'--root',str(root),'--integrated'],env=env,capture_output=True,text=True)
print((r.stdout+r.stderr)[-4000:]);raise SystemExit(r.returncode)
""".replace('@@TAR@@',repr(base64.b64encode(buf.getvalue()).decode())).replace('@@ZIP@@',repr(base64.b64encode(zipbytes).decode()))
args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
record=dict(status='PASSED' if r.returncode==0 else 'FAILED',exit_code=r.returncode,zip_sha256=hashlib.sha256(zipbytes).hexdigest(),devices=[],model_loaded=False,receiver='blue 56cd2952-compatible public sources; not a self-contained runtime install',receiver_files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},output=r.stdout+r.stderr)
(ROOT/'releases/blue-row31-20261201-r1/no-device-import.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
print((r.stdout+r.stderr)[-4000:]);raise SystemExit(r.returncode)
