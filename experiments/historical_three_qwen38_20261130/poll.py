"""Read-only compact monitor for a bounded experiment container."""
import subprocess,sys
attempt=sys.argv[1];assert attempt.isalnum()
code="""import pathlib,json,datetime
p=pathlib.Path('/home/dcat-historical-three-20261130')/ATTEMPT
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
f=p/'exit.json'
if f.exists():out['exit']=json.loads(f.read_text())
f=p/'evidence/report.json'
if f.exists():
 r=json.loads(f.read_text());out.update(status=r['status'],error=r.get('error'),repeat_exact=r.get('repeat_exact'),recovery_exact=r.get('recovery_exact'),counts_complete=r.get('counts_complete'))
 out['sites']=[len(x.get('continuous_sites') or []) for x in r.get('install',[])]
 out['stages']=[{'stage':x['stage'],'seconds':round(x['seconds'],1),'correct':sum(x['correct']),'lengths':[len(y['token_ids']) for y in x['outputs']]} for x in r['runs']]
 fs=sorted((p/'evidence').glob('calls-rank0-*.jsonl.gz'),key=lambda x:x.stat().st_mtime)
 if fs:out['active_ledger']={'name':fs[-1].name,'bytes':fs[-1].stat().st_size}
else:
 f=p/'process.log'
 if f.exists():out['tail']=f.read_text(errors='replace').splitlines()[-3:]
print(json.dumps(out))
""".replace('ATTEMPT',repr(attempt))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True)
print(r.stdout);print(r.stderr);r.check_returncode()
