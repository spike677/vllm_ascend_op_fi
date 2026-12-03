"""Install only frozen product wheels plus the optional wheel, without devices."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

REPO=Path(__file__).resolve().parents[2]
IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'


def check(product_wheels,optional_wheel,output):
    wheels=list(Path(product_wheels).glob('*.whl'))+[Path(optional_wheel)]
    if len(wheels)!=4 or len({p.name for p in wheels})!=4:raise ValueError('THREE_PRODUCT_AND_ONE_OPTIONAL_REQUIRED')
    files={f'wheels/{p.name}':p.read_bytes() for p in wheels}
    for root in ('optional_effect/src','optional_effect/tests'):
        for p in (REPO/root).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts:
                files[p.relative_to(REPO).as_posix()]=p.read_bytes()
    for p in (REPO/'tools').glob('*.py'):
        if p.stem.startswith(('effect_raw','effect_offline','effect_visual','nonfinite')):
            files[p.relative_to(REPO).as_posix()]=p.read_bytes()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tf:
        for name,raw in files.items():
            item=tarfile.TarInfo(name);item.size=len(raw);tf.addfile(item,io.BytesIO(raw))
    code='''import base64,hashlib,io,json,os,pathlib,subprocess,sys,tarfile,unittest,zipfile
root=pathlib.Path('/tmp/effect-install');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
site=pathlib.Path('/opt/effect-install')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--target',str(site),*[str(p) for p in (root/'wheels').glob('*.whl')]],check=True)
checked=0
for wheel in (root/'wheels').glob('*.whl'):
 with zipfile.ZipFile(wheel) as z:
  for name in z.namelist():
   if '.dist-info/' not in name and not name.endswith('/'):
    assert (site/name).read_bytes()==z.read(name),name
    checked+=1
assert not list(pathlib.Path('/dev').glob('davinci*')),'DEVICE_MUST_NOT_BE_MAPPED'
os.environ['PYTHONPATH']=str(site)+':'+str(root)
subprocess.run([sys.executable,'-c',"import sys,dcatpfi_effect; assert dcatpfi_effect.__file__.startswith('/opt/effect-install/'); assert 'torch' not in sys.modules; assert 'dcatpfi_effect.observer' not in sys.modules"],check=True,env=os.environ)
sys.path[:0]=[str(site),str(root)]
suite=unittest.defaultTestLoader.discover(str(root/'optional_effect/tests'))
result=unittest.TextTestRunner(verbosity=2).run(suite)
print('OPTIONAL_RESULT='+json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),wheel_files_byte_identical=checked,device_mapped=False,installed_only=True)))
raise SystemExit(not result.wasSuccessful())
'''.replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode()))
    args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g',
          '-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python',IMAGE,'-']
    remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote.encode(),capture_output=True)
    report=dict(exit_code=p.returncode,image=IMAGE,device_mapped=False,output=(p.stdout+p.stderr).decode(errors='replace'),
                files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
                product_wheels_unchanged={w.name:hashlib.sha256(w.read_bytes()).hexdigest() for w in wheels[:-1]})
    Path(output).write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
    print(report['output'][-2600:]);return p.returncode


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('product-wheels','optional-wheel','output'):p.add_argument('--'+k,required=True)
    raise SystemExit(check(**vars(p.parse_args())))
