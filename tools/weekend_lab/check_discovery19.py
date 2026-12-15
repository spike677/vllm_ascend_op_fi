"""Verify only the standalone inventory client and serving argument parser in a pinned image."""
from build_discovery19 import WHEEL,OUT,NAME,build
from q4_preflight19 import O,CONFIG,read,check,sha,KIT,REMOTE
import io
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys
import zipfile

DOCKER_CHECK="""
import sys,subprocess,json,os,zipfile,hashlib
from pathlib import Path
p=Path('/audit')
meta=json.loads((p/'args.json').read_bytes())
assert not list(Path('/dev').glob('davinci*')) and not Path('/dev/devmm_svm').exists()
w,=p.glob('*.whl')
def digest(b):return hashlib.sha256(b).hexdigest()
assert digest(w.read_bytes())==meta['sha256']
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile',str(w)],check=True)
def call(args):
 p=subprocess.run([sys.executable,'-I','-B',*args],capture_output=True,timeout=210)
 if p.returncode:raise RuntimeError(p.stderr[-1700:])
 return p.stdout
cmd=['-m','dcatpfi_field','--target',meta['target'],'--image-id',meta['image'],'--args-json','/audit/original.json','--ranks',*map(str,range(meta['size'])),'--out','/tmp/parse.json']
call(cmd)
receipt=json.loads(Path('/tmp/parse.json').read_bytes())
assert receipt['stage']=='parse' and receipt['status']=='READY_TO_DISCOVER' and not receipt['injected']
import dcatpfi_field, dcatpfi_field.worker
from dcatpfi_field.contract import catalog
where=Path(dcatpfi_field.__file__).parent
with zipfile.ZipFile(w) as z:
 names=[n for n in z.namelist() if n.startswith('dcatpfi_field/')]
 assert all((where/Path(n).name).read_bytes()==z.read(n) for n in names)
assert '/site-packages/' in str(where)
assert len(catalog(meta['target'].split('-')[0])['rows'])==41
assert [k for k in vars(dcatpfi_field.worker.ReadOnly) if not k.startswith('_')]==['dcat_inventory_v1']
receipt.update(loaded=str(where),files=len(names),zip_sha256=meta['sha256'],devices_used=False,model_loaded=False)
print('CHECK19:'+json.dumps(receipt))
"""

def reference(target):
    if target.startswith('q4-'):
        with zipfile.ZipFile(KIT) as z:args=json.loads(z.read('profiles/text18/arguments.json'))
        j=args.index('--worker-extension-cls')
        check(args[j+1]=='q4_worker17.Field','OLD_CLASS')
        return args[:j]+args[j+2:]
    base=read(O/'field18/release.json')['models']['v41']
    data=(O/'field18'/base['zip']).read_bytes()
    check(sha(data)==base['zip_sha256'],'KIT')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text=z.read('yellow-kit/start-v41.sh').decode()
        # Only read literal argument data. Never evaluate the script or edit service code.
        keys={k:next(l.split('=',1)[1] for l in text.splitlines() if l.startswith(k+'=')) for k in ['model','port']}
        tokens=shlex.split(text.split('args=(',1)[1].split(')\n',1)[0])
        return [keys.get(n[1:],n) if n.startswith('$') else n for n in tokens]

def check_remote(target):
    check(target in ('q4-a2','q4-a3','v41-a3'),'TARGET')
    check(WHEEL.read_bytes()==build(),'WHEEL')
    image=(read(CONFIG)['profiles'][target[-2:]]['reference_image_id'] if target.startswith('q4')
           else read(O/'field18/release.json')['models']['v41']['image'])
    pin=sha(WHEEL.read_bytes())
    inputs={WHEEL.name:WHEEL.read_bytes(),'original.json':json.dumps(reference(target)).encode(),
            'args.json':json.dumps(dict(size=8 if target=='v41-a3' else 2,sha256=pin,image=image,target=target)).encode(),
            'test.py':DOCKER_CHECK.encode()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for k,v in inputs.items():z.writestr(k,v)
    stage="""from pathlib import Path
import subprocess,hashlib,io,zipfile,sys,shutil,json
p=Path(sys.argv[1])
raw=sys.stdin.buffer.read()
assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
assert shutil.disk_usage('/home').free>=17*1024**3
info,=json.loads(subprocess.check_output(['docker','image','inspect',sys.argv[3]]))
assert info['Id']==sys.argv[3] and info['Architecture']=='arm64'
p.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for k in z.namelist():
  assert Path(k).name==k
  f=p/k
  if not f.exists():
   with f.open('xb') as stream:stream.write(z.read(k))
  assert f.read_bytes()==z.read(k)
"""
    data=buf.getvalue()
    root=REMOTE+'/inventory-'+target+'-'+sha(data)[:12]
    ssh=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=20','npu-dual']
    sp.run(ssh+[shlex.join(['python3','-c',stage,root,sha(data),image])],input=data,timeout=100,check=True)
    cmd=['docker','run','--rm','--network=none','--runtime','runc','--cap-drop=ALL','--cpus=3','--memory=9g',
        '-v','/dev/null:/etc/ld.so.preload:ro','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
        '-v',root+':/audit:ro','--entrypoint','bash',image,'-c',
        'cd /tmp && export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 && exec timeout 370 python -I -B /audit/test.py']
    p=sp.run(ssh+[shlex.join(cmd)],capture_output=True,timeout=450)
    if p.returncode:
        print(p.stderr.decode(errors='replace')[-1850:])
        raise SystemExit(p.returncode)
    result,=[json.loads(l[8:]) for l in p.stdout.splitlines() if l.startswith(b'CHECK19:')]
    result.update(input_sha256=sha(inputs['original.json']),check_sha256=sha(inputs['test.py']))
    check(result['declared_image_id']==image and result['args_sha256']==result['input_sha256'],'REPORT')
    out=OUT/('inventory-'+target+'-'+pin[:12]+'.json')
    b=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode()
    check(not out.exists() or out.read_bytes()==b,'OUTPUT')
    out.write_bytes(b)
    print(out.name,result['status'],result['declared_capacity'],result['declared_tp'])

if __name__=='__main__':check_remote(sys.argv[1])
