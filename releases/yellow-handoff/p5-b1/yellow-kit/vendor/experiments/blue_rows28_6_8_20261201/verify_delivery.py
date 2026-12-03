"""Independently unpack and import the actual ZIP inside a device-free container."""
import argparse,base64,hashlib,json,subprocess,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--zip-name',default='blue-rows28-6-8-20261201-r2.zip');a=p.parse_args()
    z=a.directory/a.zip_name
    script="""
import base64,hashlib,io,json,pathlib,subprocess,zipfile
raw=base64.b64decode(PAYLOAD);root=pathlib.Path(ROOT);root.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 manifest=json.loads(z.read('manifest.json'))
 for name,item in manifest.items():
  b=z.read(name);assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256'],name
 for name in z.namelist():assert (root/name).resolve().is_relative_to(root.resolve())
 z.extractall(root)
cmd=['docker','run','--rm','--runtime','runc','--network','none','--cpus','2','--memory','3g','-v',str(root)+':/bundle:ro','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/bundle/source/src:/bundle/source:/bundle/source/demo:/bundle/source/experiments/worker_core_v11_20261118','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','/bundle/validation-tools/preflight_r2.py','--source','/bundle/source']
r=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
print(json.dumps(dict(zip_sha256=hashlib.sha256(raw).hexdigest(),manifest_files=len(manifest),exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,command=cmd)))
""".replace('ROOT',repr('/home/dcat-blue-rows28-6-8-20261201/install-'+str(time.time_ns()))).replace('PAYLOAD',repr(base64.b64encode(z.read_bytes()).decode()))
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=script,text=True,capture_output=True)
    r.check_returncode();result=json.loads(r.stdout)
    assert result['zip_sha256']==hashlib.sha256(z.read_bytes()).hexdigest()
    f=a.directory/'no-device-install.json';f.write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(result['stdout'],result['stderr']);assert result['exit_code']==0
    with (a.directory/'SHA256SUMS').open('ab') as stream:stream.write((hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n').encode())
if __name__=='__main__':main()
