"""Validate the final ZIP and exercise its host installer without mapped devices."""
import argparse,base64,hashlib,json,subprocess,time,zipfile
from pathlib import Path
IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
def run(archive,output):
    archive=Path(archive);digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('manifest.json'));assert manifest['status']=='P5_B1_R4_VERIFIED'
        for item in manifest['files']:
            raw=z.read(item['path']);assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
    remote='/home/dcat-q38-full-20261201/r4-releasecheck-'+str(time.time_ns())
    create='import pathlib,shutil; assert shutil.disk_usage("/home").free>=15*1024**3; pathlib.Path('+repr(remote)+').mkdir()'
    subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=create.encode(),check=True,capture_output=True)
    subprocess.run(['scp',str(archive),'npu-dual:'+remote+'/input.zip'],check=True,capture_output=True)
    code='''import hashlib,json,os,pathlib,re,shutil,subprocess,sys,zipfile
assert not list(pathlib.Path('/dev').glob('davinci*'))
root=pathlib.Path('/tmp/release');root.mkdir()
assert hashlib.sha256(pathlib.Path('/input.zip').read_bytes()).hexdigest()==DIGEST
with zipfile.ZipFile('/input.zip') as z:
 for n in z.namelist():assert (root/n).resolve().is_relative_to(root)
 z.extractall(root)
m=json.loads((root/'manifest.json').read_bytes())
for item in m['files']:
 p=root/item['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
syntax=0
for p in root.rglob('*.sh'):
 subprocess.run(['bash','-n',str(p)],check=True);syntax+=1
for p in (root/'docs').rglob('*.md'):
 for block in re.findall(r'```sh\\n(.*?)\\n```',p.read_text(),re.S):
  subprocess.run(['bash','-n'],input=block.encode(),check=True);syntax+=1
entry=pathlib.Path('/opt/tool_0113_kitcheck/dcat');entry.mkdir(parents=True)
shutil.copy2(root/'host-entry/dcat',entry/'dcat');(entry/'dcat').chmod(0o755)
before=b'[ai_model_inj]\\npath=old-one.sh\\n[ai_model_inj]\\npath=old-two.sh\\n';(entry/'cfe.cnf').write_bytes(before)
sys.path.insert(0,str(root/'tools'));import host_setup
record=pathlib.Path('/tmp/install-record');venv=pathlib.Path('/opt/dcatpfi-r4/venv')
setup=host_setup.setup(root,hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),entry,hashlib.sha256((entry/'dcat').read_bytes()).hexdigest(),venv,record)
assert (entry/'cfe.cnf').read_bytes().startswith(before)
environment=dict(os.environ);environment['PATH']=str(entry)+':'+str(venv/'bin')+':'+environment['PATH']
checks=[]
for action in ('list fault','show 18.variance_under4','inject 18.variance_under4','query 18.variance_under4','clean 18.variance_under4'):
 p=subprocess.run([str(entry/'dcat'),action],env=environment,capture_output=True)
 assert p.returncode==5 and b'JSON_FILE=' in p.stdout,(action,p.returncode,p.stdout,p.stderr)
 checks.append(dict(command=action,exit_code=p.returncode,stdout=p.stdout.decode(),stderr=p.stderr.decode()))
 original=record/('saved-'+str(len(checks))+'.stdout');original.write_bytes(p.stdout)
 saved=record/('saved-'+str(len(checks))+'.json')
 decoded=subprocess.run([str(venv/'bin/python'),str(root/'yellow-compat/read_operation.py'),str(original),'--expected-exit','5','--output',str(saved)],env=environment,capture_output=True)
 assert decoded.returncode==0,(decoded.stdout,decoded.stderr)
 raw=json.loads(saved.read_bytes());assert raw['exit_code']==5 and raw['error']=='SERVICE_INDEX_FILE_MISSING'
 rejected=subprocess.run([str(venv/'bin/python'),str(root/'yellow-compat/read_operation.py'),str(original),'--expected-exit','0','--output',str(saved)+'.wrong'],env=environment,capture_output=True)
 assert rejected.returncode!=0 and b'OPERATION_EXIT_MISMATCH' in rejected.stderr
rollback=host_setup.rollback(record);assert (entry/'cfe.cnf').read_bytes()==before and not (entry/'dcatpfi-registry').exists()
commands=[]
for p in sorted(record.glob('command-*.json')):
 item=json.loads(p.read_bytes());item.update(stdout=p.with_suffix('.stdout').read_text(),stderr=p.with_suffix('.stderr').read_text());commands.append(item)
result=dict(status='PASSED',device_mapped=False,zip_sha256=DIGEST,files=len(m['files']),shell_blocks=syntax,installer=setup,rollback=rollback,commands=commands,missing_service_negatives=checks,scope='Actual final ZIP; simulated dcat; no live NPU service and no Yellow ELF claim')
print('RELEASE_CHECK='+json.dumps(result))
'''.replace('DIGEST',repr(digest))
    command=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-v',remote+'/input.zip:/input.zip:ro','--entrypoint','python',IMAGE,'-']
    wrapper='import base64,subprocess; raise SystemExit(subprocess.run('+repr(command)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=wrapper.encode(),capture_output=True)
    text=(p.stdout+p.stderr).decode(errors='replace');line=next((s for s in text.splitlines() if s.startswith('RELEASE_CHECK=')),None)
    result=json.loads(line.split('=',1)[1]) if line else dict(status='FAILED')
    result.update(exit_code=p.returncode,output=text,remote_archive=remote+'/input.zip')
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('status','exit_code','files','shell_blocks','zip_sha256')}))
    if p.returncode:print(text[-5000:])
    return p.returncode
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--output',required=True);raise SystemExit(run(**vars(p.parse_args())))
