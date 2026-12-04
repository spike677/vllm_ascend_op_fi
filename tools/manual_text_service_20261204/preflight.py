"""Read-only real service checks, then request its normal audited shutdown."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path

root=Path(sys.argv[1]);ev=root/'evidence';out=root/'preflight';out.mkdir(exist_ok=True)
deadline=time.monotonic()+650
while not (ev/'owner-demo-ready.json').exists():
    if (root/'summary.json').exists():raise RuntimeError((root/'summary.json').read_text())
    if time.monotonic()>deadline:raise TimeoutError('READINESS_TIMEOUT')
    time.sleep(2)
ready=json.loads((ev/'normal/ready.json').read_bytes())
assert len(ready['capabilities'])==23
commands=[]
for i,(name,rows) in enumerate(ready['capabilities'].items()):
    assert len(rows)==2 and all(x['product_qualified'] and x['environment_status']=='VERIFIED_ENVIRONMENT' for x in rows),(name,rows)
    env=dict(os.environ,LANG='C.UTF-8',LC_ALL='C.UTF-8',DCATPFI_VENV='/opt/dcatpfi/venv312',DCAT_REFERENCE_HOST=str(root/'source/reference_host'),
             DCAT_L3=str(ev/'normal/frontend-l3.json'),DCAT_SOCKET=ready['product_sockets'][name],DEMONCAT_RUNTIME_DIR=str(root/'preflight-runtime'),
             PATH='/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat:/opt/dcatpfi/venv312/bin:'+os.environ['PATH'])
    env.pop('PYTHONPATH',None);env.pop('DCAT_SESSION',None)
    for action in ('list fault','show '+name):
        run=subprocess.run(['/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat',action],env=env,capture_output=True,timeout=90)
        stem=str(i)+'-'+action.split()[0]
        (out/(stem+'.stdout')).write_bytes(run.stdout);(out/(stem+'.stderr')).write_bytes(run.stderr)
        commands.append(dict(mechanism=name,command=action,exit_code=run.returncode,stdout_sha256=hashlib.sha256(run.stdout).hexdigest()))
        assert run.returncode==0 and name.encode() in run.stdout,(name,action,run.returncode,run.stdout[-500:],run.stderr[-500:])
    print('READONLY_CAPABILITY_PASSED',name,flush=True)
socket='/run/dcatpfi-b1/'+root.name+'/normal/inference.sock'
for endpoint in ('health','audit'):
    run=subprocess.run(['curl','--silent','--show-error','--unix-socket',socket,'http://localhost/'+endpoint],capture_output=True,check=True)
    (out/(endpoint+'.json')).write_bytes(run.stdout);value=json.loads(run.stdout)
    if endpoint=='health':assert value['ready'] is True
    else:assert len(value['ranks'])==2 and all(r[k]==0 for r in value['ranks'] for k in ('leases','owners','bindings','wrappers'))
report=dict(status='PASSED_READONLY_NO_INJECTION',root=str(root),mechanisms=23,library_rows=25,commands=commands,health_ready=True,audit_zero=True)
(out/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(ev/'owner-finish').write_text('read-only preflight passed; normal audited shutdown\n')
print('PREFLIGHT_PASSED_SHUTDOWN_REQUESTED',flush=True)
