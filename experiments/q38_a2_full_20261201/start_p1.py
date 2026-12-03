import argparse,base64,hashlib,io,json,subprocess,tarfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
from launcher import CASES,case_timeout,window_timeout,run_command
parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='+',choices=sorted(CASES),default=['smoke18','smoke38']);parser.add_argument('--run-only',nargs='+')
parser.add_argument('--implementation',type=Path);parser.add_argument('--native-directory',type=Path)
parser.add_argument('--installed-candidate',type=Path);parser.add_argument('--dcat-smoke',action='store_true')
parser.add_argument('--formal-directory',type=Path)
parser.add_argument('--formal-large-smoke',action='store_true')
parser.add_argument('--forced-recovery-before',choices=['external.row2_faulty_requant','external.row14_int8_token_post','both_persistent']);args=parser.parse_args()
final=any(c.startswith(('full_','cross_')) for c in args.cases)
entry=all(c.startswith('entry_') for c in args.cases)
if entry and (args.implementation or not args.native_directory):
    parser.error('Entry census requires Native binaries but must not claim a frozen implementation')
if not entry and (bool(args.implementation)!=bool(args.native_directory) or (final and not args.implementation)):
    parser.error('Final profiles require the release provenance record and all three Native binaries')
if len(args.cases)>2 or len(set(args.cases))!=len(args.cases):
    parser.error('Each bounded isolation window permits one or two distinct jobs')
if args.run_only is not None and len(args.cases)!=1:parser.error('--run-only requires one profile job')
if args.forced_recovery_before and len(args.cases)!=1:parser.error('Forced recovery merges into one existing text window')
if args.installed_candidate and not args.implementation:parser.error('Installed candidate requires checked release provenance')
if args.dcat_smoke and (not args.installed_candidate or any(c not in ('full_text','cross_text','full_batch','cross_batch') for c in args.cases)):
    parser.error('dcat smoke requires installed wheels and a text or B8 window')
for case in args.cases:run_command(case,args.run_only,args.forced_recovery_before)
from source_snapshot import source_files
files=source_files(REPO)
identities={}
if args.implementation:
    from frozen_snapshot import build
    files,identities=build(REPO,args.implementation,args.native_directory)
elif entry:
    from entry_census import candidate_snapshot
    files,identities=candidate_snapshot(REPO,args.native_directory)
if args.installed_candidate:
    from installed_wheel_probe import candidate_files
    files.update(candidate_files(REPO,args.installed_candidate,json.loads(args.implementation.read_bytes())))
formal_sha=None
if args.formal_directory:
    if not args.installed_candidate:parser.error('Formal mode requires installed frozen wheels')
    for name in ('formal-registry.json','candidate-frontend-l3.json'):
        files['formal/'+name]=(args.formal_directory/name).read_bytes()
    formal_sha=hashlib.sha256(files['formal/formal-registry.json']).hexdigest()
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
    job=root/case;job.mkdir();timeout=@@BUDGETS@@[case];jobs.append(dict(path=str(job),timeout=timeout))
    env=dict(CASE=case,IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',SOURCE=str(source),MODEL='/home/models/Eco-Tech/Qwen3.8-27B-w8a8',CARDS='2,5',TIMEOUT_SECONDS=str(timeout))
    if @@RUN_ONLY@@ is not None:env['RUN_ONLY_JSON']=json.dumps(@@RUN_ONLY@@)
    if @@FORCED_RECOVERY@@ is not None:env['FORCED_RECOVERY_BEFORE']=@@FORCED_RECOVERY@@
    if @@INSTALLED@@:env['INSTALLED_CANDIDATE']='1'
    if @@DCAT@@:env['DCAT_SMOKE']='1'
    if @@FORMAL@@:env['DCAT_FORMAL_REGISTRY_SHA']=@@FORMAL@@
    if @@LARGE@@:env['DCAT_FORMAL_LARGE']='1'
    (job/'job.env').write_text(''.join(k+'='+shlex.quote(v)+'\\n' for k,v in env.items()))
controller='''import json,pathlib,subprocess,time,datetime
root=pathlib.Path(ROOT);source=root/'source';results=[]
monitor=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(source/'experiments/q38_a2_full_20261201/exclusive_window.py'),str(root),'@@WINDOW@@'],stdout=(root/'monitor.log').open('w'),stderr=subprocess.STDOUT)
try:
 time.sleep(10)
 if monitor.poll() is not None:raise RuntimeError('ISOLATION_EXITED')
 for item in JOBS:
  job=item['path']
  if monitor.poll() is not None:raise RuntimeError('ISOLATION_EXITED_BEFORE_JOB')
  r=subprocess.run(['/root/miniconda3/bin/python','-S',str(source/'experiments/q38_a2_full_20261201/launcher.py'),'--job',job],stdout=(pathlib.Path(job)/'controller.log').open('w'),stderr=subprocess.STDOUT,timeout=item['timeout']+60)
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
""".replace('@@PAYLOAD@@',repr(base64.b64encode(buf.getvalue()).decode())).replace('@@SHA@@',msha).replace('@@CASES@@',repr(args.cases)).replace('@@BUDGETS@@',repr({c:case_timeout(c) for c in args.cases})).replace('@@WINDOW@@',str(window_timeout(args.cases))).replace('@@RUN_ONLY@@',repr(args.run_only))
remote=remote.replace('@@FORCED_RECOVERY@@',repr(args.forced_recovery_before))
if args.formal_large_smoke and (not args.formal_directory or args.cases!=['cross_text']):parser.error('FORMAL_LARGE_EXACT_TEXT_CASE_REQUIRED')
remote=remote.replace('@@FORMAL@@',repr(formal_sha)).replace('@@LARGE@@',repr(args.formal_large_smoke))
remote=remote.replace('@@INSTALLED@@',repr(bool(args.installed_candidate))).replace('@@DCAT@@',repr(args.dcat_smoke))
compile(remote,'remote.py','exec')
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,capture_output=True,text=True);r.check_returncode()
rec=json.loads(r.stdout);rec.update(identities);target=HERE/('p1-launch-'+str(time.time_ns())+'.json');target.write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec))
