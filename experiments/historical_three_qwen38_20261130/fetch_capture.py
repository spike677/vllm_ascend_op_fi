"""Fetch bounded, completed statistics evidence with byte-preserving ZIP/SHA."""
import base64,hashlib,json,pathlib,subprocess,sys,zipfile,io
attempt=sys.argv[1]
assert attempt.isalnum()
program=r'''
import pathlib,json,hashlib,base64,zipfile,io
p=pathlib.Path('/home/dcat-historical-three-20261130')/ATTEMPT
assert json.loads((p/'exit.json').read_text())['exit_code']==0,'RUN_NOT_FINISHED'
report=json.loads((p/'evidence/report.json').read_text())
diagnostic=report.get('diagnostic_no_injection') is True and all(r.get('fault') is False for run in report['runs'] for r in run.get('ranks',[]))
assert (report.get('observer_transparent') or diagnostic) and report.get('msprobe_started'),'CAPTURE_NOT_VALIDATED'
files=[f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
assert sum(f.stat().st_size for f in files)<100*1024*1024,'ARCHIVE_BUDGET'
inventory={str(f.relative_to(p)):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in files}
observer=pathlib.Path('/home/batch-scale-dynamic-msprobe-20261023/python_packages/msprobe')
observer_identity={str(f.relative_to(observer)):hashlib.sha256(f.read_bytes()).hexdigest() for f in observer.rglob('*.py')}
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.writestr(str(f.relative_to(p)),f.read_bytes())
 z.writestr('capture-manifest.json',json.dumps(inventory,indent=2))
 z.writestr('msprobe-source-manifest.json',json.dumps(observer_identity,indent=2))
 for f in ['installed.json','constraints.txt']:
  z.writestr('observer-dependencies/'+f,(p.parent/'msprobe-deps'/f).read_bytes())
 z.writestr('cpu-preflight.log',(p.parent/'msprobe-preflight-r4/cpu.log').read_bytes())
raw=buf.getvalue();assert len(raw)<20*1024*1024
print(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'zip_base64':base64.b64encode(raw).decode()}))
'''.replace('ATTEMPT',repr(attempt))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=program,text=True,capture_output=True);r.check_returncode()
result=json.loads(r.stdout);raw=base64.b64decode(result.pop('zip_base64'));assert hashlib.sha256(raw).hexdigest()==result['sha256']
root=pathlib.Path(__file__).parent/'evidence';root.mkdir(exist_ok=True)
(root/(attempt+'-msprobe.zip')).write_bytes(raw)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    manifest=json.loads(z.read('capture-manifest.json'))
    for name,identity in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==identity['sha256']
result['files_verified']=len(manifest)
(root/(attempt+'-msprobe-archive.json')).write_bytes((json.dumps(result,indent=2)+'\n').encode())
print(json.dumps(result,indent=2))
