"""Bounded 2/5 windows. No retries, no overwrite and no qualification."""
from pathlib import Path
import os,sys,hashlib,json,time,subprocess as sp,shutil

def execute():
    root=Path.cwd()
    assert root.name.startswith('dcat-blue-queue-')
    order=json.loads((root/'order.json').read_text())
    def report(**event):
        with (root/'journal.jsonl').open('a') as f:
            f.write(json.dumps(dict(at=time.time(),**event))+'\n')
    def safe():
        guard=root.parent/'weekend-20261211/status.json'
        return not (root/'STOP').exists() and Path('/proc/1153272').exists() and time.time()-guard.stat().st_mtime<90 and time.time()<1797210000
    prev=root.parent/order['previous']
    report(event='WAIT',previous=prev.name)
    while not (prev/'SHA256SUMS.json').exists():
        if not safe() or (prev/'STOP').exists():return
        time.sleep(10)
    for job in order['jobs']:
        name=job['name'];folder=root.parent/name
        assert name.startswith('dcat-blue-') and folder.resolve().parent==root.parent
        if not safe() or (prev/'STOP').exists() or (folder/'STOP').exists():break
        assert json.loads((prev/'state.json').read_text())['closed']
        assert not (folder/'controller.log').exists()
        assert hashlib.sha256((folder/'input.json').read_bytes()).hexdigest()==job['sha']
        for k,h in json.loads((folder/'input.json').read_bytes()).items():
            assert Path(k).name==k and hashlib.sha256((folder/k).read_bytes()).hexdigest()==h
        time.sleep(12)
        if not safe() or (prev/'STOP').exists() or (folder/'STOP').exists():break
        assert shutil.disk_usage('/home').free>=10*1024**3
        with (folder/'controller.log').open('xb') as log:
            process=sp.Popen(['python3','run_window.py'],cwd=folder,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
            report(event='OPEN',name=name,pid=process.pid)
            code=process.wait()
        report(event='EXIT',name=name,code=code)
        if not (folder/'SHA256SUMS.json').exists():break
        # Keep disjoint combinations independent; never proceed on incomplete shutdown.
        if sp.run(['docker','inspect','--format','{{.State.Running}}',name],capture_output=True,text=True).stdout.strip()!='false':break
        prev=folder
    report(event='END')

def jobs():
    from prepare import sample
    from prepare_roles import build
    n='dcat-blue-glm-1212-g2'
    yield n,sample(n)
    for i,(model,image) in enumerate([('v2lite','026'),('glm','026'),('v2lite','qwen4'),('glm','qwen4'),('qwen2','026'),('qwen2','026')]):
        name=f'dcat-blue-{model}-{image}-1212-t1'+('-native' if i==5 else '')
        bundle=build(model,image,name)
        port=str(19635+i).encode()
        for k in ('launch.json','launch.sh'):bundle[k]=bundle[k].replace(b'19632',port)
        yield name,bundle

def stage(start):
    from prepare import upload,remote
    template=dict(previous='dcat-blue-q4-1212-s2',jobs=[])
    for n,f in jobs():
        cmd=json.loads(f['launch.json'])
        port=cmd[cmd.index('--port')+1]
        assert ('DCAT_B3_PORT='+port).encode() in f['launch.sh'].splitlines()[3] or ('DCAT_B3_PORT='+port).encode() in f['launch.sh']
        for k,v in f.items():
            if k.endswith('.py'):compile(v,k,'exec')
        print(n,port,flush=True)
        if start:
            upload(n,f,stage=True)
            template['jobs'].append(dict(name=n,sha=hashlib.sha256(f['input.json']).hexdigest()))
    if start:
        upload('dcat-blue-queue-1212-a',{'sequential.py':Path(__file__).read_bytes(),'order.json':json.dumps(template).encode()},stage=True)
        print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-a')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':
    if sys.argv[1:]==['--execute']:execute()
    elif sys.argv[1:]==['--blue-glm-sampling','--blue-force-trial','--blue-holdout']:stage(True)
    else:stage(False)
