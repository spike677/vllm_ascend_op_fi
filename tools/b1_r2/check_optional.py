"""Run the optional package's tests against only the installed four wheels."""
import argparse, base64, hashlib, io, json, subprocess, tarfile
from pathlib import Path

IMAGE = 'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
ROOT = Path(__file__).resolve().parents[2]

def run(candidate, optional, output):
    files = {'wheels/'+p.name:p.read_bytes() for p in Path(candidate).glob('wheels/*.whl')}
    p=Path(optional);files['wheels/'+p.name]=p.read_bytes()
    for folder in ('tests','src'):
        for p in (ROOT/'optional_effect'/folder).rglob('*.py'):
            files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    vendor=ROOT/'optional_effect/src/dcatpfi_effect/vendor-manifest.json'
    files[vendor.relative_to(ROOT).as_posix()]=vendor.read_bytes()
    for row in json.loads(vendor.read_bytes())['files'].values():
        files[row['source']]=(ROOT/row['source']).read_bytes()
    raw=io.BytesIO()
    with tarfile.open(fileobj=raw,mode='w:gz') as tf:
        for n,b in files.items():
            m=tarfile.TarInfo(n);m.size=len(b);tf.addfile(m,io.BytesIO(b))
    code='''import base64,io,json,os,pathlib,subprocess,sys,tarfile,unittest,zipfile
root=pathlib.Path('/tmp/effect-install');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
site=pathlib.Path('/opt/effect-test');wheels=list((root/'wheels').glob('*.whl'));assert len(wheels)==4
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(site),*[str(p) for p in wheels]],check=True)
assert not list(pathlib.Path('/dev').glob('davinci*'))
sys.path[:0]=[str(site),str(root)];os.environ['PYTHONPATH']=str(site)+':'+str(root);os.chdir(root)
count=0
for wheel in wheels:
 with zipfile.ZipFile(wheel) as z:
  for n in z.namelist():
   if n.endswith('.py'):
    assert (site/n).read_bytes()==z.read(n),n;count+=1
import dcatpfi_effect.host
assert pathlib.Path(dcatpfi_effect.host.__file__).is_relative_to(site)
suite=unittest.defaultTestLoader.discover(str(root/'optional_effect/tests'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
print('OPTIONAL_RESULT='+json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),wheel_files_byte_identical=count,device_mapped=False,installed_only=True)))
raise SystemExit(not result.wasSuccessful())
'''.replace('PAYLOAD',repr(base64.b64encode(raw.getvalue()).decode()))
    command=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python',IMAGE,'-']
    remote='import subprocess,base64\nraise SystemExit(subprocess.run('+repr(command)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    proc=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    text=(proc.stdout+proc.stderr).decode(errors='replace')
    result=dict(exit_code=proc.returncode,image=IMAGE,device_mapped=False,output=text,files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
    Path(output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print('\n'.join(line for line in text.splitlines() if line.startswith('OPTIONAL_RESULT=')))
    if proc.returncode:print(text[-5000:])
    return proc.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('candidate','optional','output'):p.add_argument('--'+n,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
