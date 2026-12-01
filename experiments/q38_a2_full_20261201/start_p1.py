import argparse,base64,hashlib,io,json,subprocess,tarfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='+',choices=('smoke18','smoke38','wave_quant','wave_vision','wave_reverse','wave_module','wave_outputs','wave_visual_more','wave_conv20','wave_sampling','wave_persistent21','wave_persistent12','census'),default=['smoke18','smoke38']);args=parser.parse_args()
files={}
for folder in ('src','fault_injection','tools','dcatpfi_tools','experiments/worker_core_v11_20261118','experiments/blue_rows14_40_38_20261201','experiments/q38_a2_full_20261201'):
    for p in (REPO/folder).rglob('*'):
        if p.is_file() and p.suffix in ('.py','.cpp','.json') and '__pycache__' not in p.parts and 'evidence' not in p.parts and p.stat().st_size<2_000_000:files[p.relative_to(REPO).as_posix()]=p.read_bytes()
monitor=(REPO/'experiments/historical_three_qwen38_20261130/exclusive_window.py').read_text()
monitor=monitor.replace("c['Config'].get('Labels',{}).get", "(c['Config'].get('Labels') or {}).get").replace("=='historical-three'", "in ('historical-three','q38-full')")
files['experiments/q38_a2_full_20261201/exclusive_window.py']=monitor.encode()
manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())}
files['source_manifest.json']=(json.dumps(manifest,indent=2)+'\n').encode();msha=hashlib.sha256(files['source_manifest.json']).hexdigest()
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
    for n,b in files.items():
        i=tarfile.TarInfo(n);i.size=len(b);t.addfile(i,io.BytesIO(b))
remote="""import base64,io,json,pathlib,subprocess,tarfile,time,shlex
root=pathlib.Path('/home/dcat-q38-full-20261201')/('p1-'+str(time.time_ns()));root.mkdir(parents=True,exist_ok=False)
source=root/'source';source.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(@@PAYLOAD@@)),mode='r:gz') as t:
    for m in t.getmembers():assert m.isfile() and (source/m.name).resolve().is_relative_to(source)
    t.extractall(source)
jobs=[]
for case in @@CASES@@:
    job=root/case;job.mkdir();jobs.append(str(job))
    env=dict(CASE=case,IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',SOURCE=str(source),MODEL='/home/models/Eco-Tech/Qwen3.8-27B-w8a8',CARDS='2,5',TIMEOUT_SECONDS='1500')
    (job/'job.env').write_text(''.join(k+'='+shlex.quote(v)+'\\n' for k,v in env.items()))
controller='''import json,pathlib,subprocess,time,datetime
root=pathlib.Path(ROOT);source=root/'source';results=[]
monitor=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(source/'experiments/q38_a2_full_20261201/exclusive_window.py'),str(root),'3300'],stdout=(root/'monitor.log').open('w'),stderr=subprocess.STDOUT)
try:
 time.sleep(10)
 if monitor.poll() is not None:raise RuntimeError('ISOLATION_EXITED')
 for job in JOBS:
  r=subprocess.run(['/root/miniconda3/bin/python','-S',str(source/'experiments/q38_a2_full_20261201/launcher.py'),'--job',job],stdout=(pathlib.Path(job)/'controller.log').open('w'),stderr=subprocess.STDOUT,timeout=1560)
  results.append(dict(job=job,exit_code=r.returncode))
  if r.returncode:break
except BaseException as e:results.append(dict(error=repr(e)))
finally:
 (root/'release').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())
 try:monitor.wait(timeout=45)
 except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
 (root/'summary.json').write_text(json.dumps(dict(results=results,isolation_removed=monitor.poll() is not None,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
'''.replace('ROOT',repr(str(root))).replace('JOBS',repr(jobs))
compile(controller,'controller.py','exec');(root/'controller.py').write_text(controller)
p=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(root/'controller.py')],stdout=(root/'controller.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(root=str(root),pid=p.pid,source_manifest_sha256='@@SHA@@')))
""".replace('@@PAYLOAD@@',repr(base64.b64encode(buf.getvalue()).decode())).replace('@@SHA@@',msha).replace('@@CASES@@',repr(args.cases))
compile(remote,'remote.py','exec')
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,capture_output=True,text=True);r.check_returncode()
rec=json.loads(r.stdout);target=HERE/('p1-launch-'+str(time.time_ns())+'.json');target.write_text(json.dumps(rec,indent=2)+'\n');print(r.stdout)
