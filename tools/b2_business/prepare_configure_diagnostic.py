"""One non-injecting diagnostic; unchanged wheels, observed longer configure wait."""
import argparse, hashlib, io, json, tarfile
from pathlib import Path

HOST = '''import json,sys,time
from pathlib import Path
from dcatpfi_tools import serving_start
record=Path(sys.argv[sys.argv.index('--evidence-root')+1]).parent/'configure-rpc-timing.jsonl'
original=serving_start.HTTPExecutor.collective_rpc
def observed(self,method,*,args=(),kwargs=None,timeout=120):
    action=args[0] if args and isinstance(args[0],str) else None
    measured=method=='demoncat_deployment_control' and action=='configure'
    if measured:timeout=600
    start=time.monotonic()
    row=dict(method=method,action=action,timeout=timeout,diagnostic_only=True)
    try:
        result=original(self,method,args=args,kwargs=kwargs,timeout=timeout)
        row.update(status='RETURNED',ranks=[r.get('rank') for r in result] if isinstance(result,list) and all(isinstance(r,dict) for r in result) else None)
        return result
    except BaseException as error:
        row.update(status='FAILED',error_type=type(error).__name__,reason=str(error));raise
    finally:
        row['elapsed_seconds']=time.monotonic()-start
        with record.open('a') as stream:stream.write(json.dumps(row)+'\\n')
serving_start.HTTPExecutor.collective_rpc=observed
serving_start.main()
'''

def prepare(package,output):
    output=Path(output)
    if output.exists():raise ValueError('NEW_DIAGNOSTIC_DIRECTORY_REQUIRED')
    with tarfile.open(Path(package)/'input.tar.gz') as tf:
        files={m.name:tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    files.pop('manifest.json')
    controller=files['window.py'].decode()
    before="host_args=[str(venv/'bin/dcatpfi-host'),'--config'"
    if controller.count(before)!=1:raise ValueError('DIAGNOSTIC_HOST_TEMPLATE_CHANGED')
    controller=controller.replace(before,"host_args=[str(venv/'bin/python'),str(source/'configure_diagnostic_host.py'),'--config'")
    # The public host and Worker perform all original checks. This test only
    # changes the caller deadline; no failure is converted into a pass.
    controller=controller.replace("wait_path(service/'ready.json',600,[host,container])","wait_path(service/'ready.json',900,[host,container])")
    files['window.py']=controller.encode();files['configure_diagnostic_host.py']=HOST.encode()
    job=json.loads(files['job.json']);job.update(demos=[],diagnostic_only=True,
        diagnostic='No injection; unchanged wheels; configure caller deadline 600s with timing. Not a formal qualification result.')
    job['tool_manifest_sha256']=hashlib.sha256(json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in sorted(files.items()) if n.endswith('.py')},sort_keys=True).encode()).hexdigest()
    files['job.json']=(json.dumps(job,indent=2)+'\n').encode()
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    files['manifest.json']=(json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()},indent=2)+'\n').encode()
    output.mkdir(parents=True)
    with tarfile.open(output/'input.tar.gz','w:gz') as tf:
        for name,raw in files.items():
            member=tarfile.TarInfo(name);member.size=len(raw);tf.addfile(member,io.BytesIO(raw))
    result=dict(status='PREPARED_DIAGNOSTIC_ONLY',source_package=str(package),mechanisms=job['mechanisms'],
        implementation_sha256=job['implementation_sha256'],source_commit=job['source_commit'],
        archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),injection=False,qualification_granted=False)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('package','output'):p.add_argument('--'+name,required=True)
    result=prepare(**vars(p.parse_args()));print(json.dumps({k:v for k,v in result.items() if k!='mechanisms'}))
