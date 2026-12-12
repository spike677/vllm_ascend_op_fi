"""Run an exact ZIP dry run via the pre-existing 124 image without card or model mounts."""
from image_stage import P,identity,remote,sys,hashlib,json
import subprocess
def main(label):
    assert label.isalnum()
    d=P/'yellow-a3'
    z=d/f'v4-trial-{label}.zip'
    sha=hashlib.sha256(z.read_bytes()).hexdigest()
    base='/home/dcat-q38-full-20261201/weekend-20261211/kit-v4-'+sha[:12]
    m=identity('v4')
    remote('import pathlib,shutil; assert shutil.disk_usage("/home").free>=10*1024**3; pathlib.Path('+repr(base)+').mkdir(exist_ok=False)')
    subprocess.run(['scp','-q',str(z),'npu-dual:'+base+'/kit.zip'],check=True)
    code="""import json,zipfile,pathlib,hashlib,subprocess,shutil
p=pathlib.Path(base)
assert shutil.disk_usage('/home').free>=10*1024**3
assert hashlib.sha256((p/'kit.zip').read_bytes()).hexdigest()==sha
info=json.loads(subprocess.check_output(['docker','image','inspect',image]))[0]
assert info['Id']==image and info['Architecture']=='arm64' and any(i.endswith('@'+digest) for i in info['RepoDigests'])
with zipfile.ZipFile(p/'kit.zip') as z:
 for n in z.namelist():
  assert not n.startswith('/') and '..' not in n.split('/')
 z.extractall(p/'kit')
(p/'out').mkdir()
cmd=['docker','run','--runtime','runc','--name','dcat-v4-verify-'+sha[:12],'--network','none','--cpus','2','--memory','6g',
 '--entrypoint','bash','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-v','/dev/null:/etc/ld.so.preload:ro',
 '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',str(p/'kit')+':/kit:ro','-v',str(p/'out')+':/out',image,
 '-ec','cd /kit; for f in *.sh; do bash -n "$f"; done; bash install-v4.sh /out/offline; bash start-v4.sh plain --print > /out/plain.argv; bash start-v4.sh tools --print > /out/tools.argv; python -B collect-v4.py /out /out/partial.zip']
(p/'command.json').write_text(json.dumps(cmd))
with (p/'run.log').open('wb') as log:
 result=subprocess.run(cmd,stdout=log,stderr=log,timeout=620)
files={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file() and 'kit' not in f.relative_to(p).parts}
(p/'SHA256SUMS.json').write_text(json.dumps(files,indent=2))
print(json.dumps(dict(exit_code=result.returncode,files=files,tail=(p/'run.log').read_text()[-600:])))
"""
    receipt=json.loads(remote('base='+repr(base)+'\nimage='+repr(m['config_id'])+'\ndigest='+repr(m['arm64_manifest_digest'])+'\nsha='+repr(sha)+'\n'+code))
    print(receipt.pop('tail'))
    receipt.update(image=m['config_id'],archive_sha256=sha,devices=[],qualification_granted=False,remote=base)
    (d/f'v4-trial-{label}-offline.json').write_bytes((json.dumps(receipt,indent=2)+'\n').encode())
    assert receipt['exit_code']==0 and 'out/offline/installed.json' in receipt['files']
if __name__=='__main__':main(sys.argv[1])
