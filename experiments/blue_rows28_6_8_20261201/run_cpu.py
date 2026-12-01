"""Run torch CPU fixtures in the pinned image without exposing any NPU device."""
import base64,hashlib,io,json,pathlib,subprocess,tarfile,time
HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parents[1]
files={}
for folder in ('src','fault_injection','experiments/worker_core_v11_20261118','tools'):
    for f in (REPO/folder).rglob('*.py'):
        files[f.relative_to(REPO).as_posix()]=f.read_bytes()
for f in HERE.glob('test_*.py'):files['tests/'+f.name]=f.read_bytes()
for f in (REPO/'tests/worker_extension').glob('*.py'):files['fixtures/'+f.name]=f.read_bytes()
for name in ('test_product_mode.py','test_external_generation_range.py','test_external_provider.py','test_external_vision.py'):
    files['tests/'+name]=(REPO/'tests/worker_extension'/name).read_bytes()
manifest={n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items())}
stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w:gz') as tar:
    for n,b in files.items():
        item=tarfile.TarInfo(n);item.size=len(b);tar.addfile(item,io.BytesIO(b))
remote="""
import base64,io,json,pathlib,subprocess,tarfile
root=pathlib.Path(ROOT);root.mkdir(parents=True,exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tar:tar.extractall(root)
cmd=['docker','run','--rm','--runtime','runc','--network','none','--cpus','2','--memory','3g','-v',str(root)+':/source:ro','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','-e','PYTHONPATH=/source/src:/source:/source/fixtures','-e','PYTHONDONTWRITEBYTECODE=1','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-m','unittest','discover','-s','/source/tests','-v']
r=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
print(json.dumps(dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,command=cmd)))
""".replace('ROOT',repr('/home/dcat-blue-rows28-6-8-20261201/cpu-'+str(time.time_ns()))).replace('PAYLOAD',repr(base64.b64encode(stream.getvalue()).decode()))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
r.check_returncode();result=json.loads(r.stdout)
result['source_files']=manifest
result['source_manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
(HERE/'cpu.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(result['stderr']);print('exit_code:',result['exit_code']);raise SystemExit(result['exit_code'])
