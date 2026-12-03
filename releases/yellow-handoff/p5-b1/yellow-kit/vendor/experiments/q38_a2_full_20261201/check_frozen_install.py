"""Install the three committed wheels in the A2 image without any device."""
import argparse,base64,io,json,subprocess,tarfile
from pathlib import Path

def run(candidate,output):
    buf=candidate.read_bytes()
    inside='''import pathlib,subprocess,sys,json
sys.path.insert(0,'/input')
from check import check
wheels=sorted(str(p) for p in pathlib.Path('/input/candidate/wheels').glob('*.whl'))
assert len(wheels)==3
subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-index','--no-compile','--target','/tmp/frozen-site',*wheels],check=True)
r=check('/tmp/frozen-site','/input/candidate')
pathlib.Path('/out/install-check.json').write_text(json.dumps(r,indent=2)+'\\n')
raise SystemExit(not r['passed'])
'''
    remote='''import base64,io,json,pathlib,subprocess,tarfile,time
r=pathlib.Path('/home/dcat-q38-full-20261201')/('install-'+str(time.time_ns()));r.mkdir();s=r/'input';s.mkdir();o=r/'output';o.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as t:
 for m in t.getmembers():assert m.isfile() and (s/m.name).resolve().is_relative_to(s)
 t.extractall(s)
cmd=['docker','run','--rm','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-v',str(s)+':/input:ro','-v',str(o)+':/out','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-c',INSIDE]
v=subprocess.run(cmd,capture_output=True,text=True);(o/'install.log').write_text(v.stdout+v.stderr)
if v.returncode:raise RuntimeError(v.stdout+v.stderr)
record=json.loads((o/'install-check.json').read_text());record.update(remote=str(r),device_mapped=False)
print(json.dumps(record))
'''.replace('PAYLOAD',repr(base64.b64encode(buf).decode())).replace('INSIDE',repr(inside))
    v=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
    if v.returncode:raise RuntimeError(v.stdout+v.stderr)
    record=json.loads(v.stdout);output.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(record))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.candidate,a.output)
