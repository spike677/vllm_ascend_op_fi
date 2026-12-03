"""Run the real simulated entry in the pinned CPU-only image."""
import argparse,base64,hashlib,io,json,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def run(authority,output):
    files={p.relative_to(ROOT).as_posix():p.read_bytes() for p in (ROOT/'dcatpfi_tools').rglob('*') if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts}
    files.update({p.relative_to(ROOT).as_posix():p.read_bytes() for p in (ROOT/'src/demoncat').rglob('*.py') if '__pycache__' not in p.parts})
    for name in ('tools/check_legacy_entry.py','tools/legacy-cfe-bin/dcat','tools/legacy-cfe-bin/dcatpfi-registry'):files[name]=(ROOT/name).read_bytes()
    legacy=ROOT/'releases/blue-q38-a2-v1-p5-a1-20261203'
    for p in (legacy/'reviewer/dcatpfi_tools').rglob('*'):
        if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts:files['legacy/'+p.relative_to(legacy).as_posix()]=p.read_bytes()
    for name in ('acceptance.cfe','acceptance-l3.json'):files['legacy/registration/'+name]=(legacy/'registration'/name).read_bytes()
    files['yellow-six.json']=(ROOT/'docs/worker_core_v1/q38_a2_full_20261201/yellow-six-command-outputs.json').read_bytes()
    files['authority.json']=Path(authority).read_bytes()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tf:
        for name,raw in files.items():
            item=tarfile.TarInfo(name);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
    code="""import base64,io,json,os,pathlib,sys,tarfile
root=pathlib.Path('/tmp/legacy-entry');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
assert not list(pathlib.Path('/dev').glob('davinci*'))
sys.path.insert(0,str(root));os.chdir(root)
from tools.check_legacy_entry import run
code=run(root/'authority.json',root/'result.json')
print('ENTRY_RESULT='+json.dumps(json.loads((root/'result.json').read_bytes())))
raise SystemExit(code)
""".replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode()))
    args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','1g','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
    remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    line=next((x for x in p.stdout.decode().splitlines() if x.startswith('ENTRY_RESULT=')),None)
    report=json.loads(line[len('ENTRY_RESULT='):]) if line else dict(status='FAILED',output=(p.stdout+p.stderr).decode(errors='replace'))
    report.update(exit_code=p.returncode,device_mapped=False,files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','files')}));return p.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authority',required=True);p.add_argument('--output',required=True)
    raise SystemExit(run(**vars(p.parse_args())))
