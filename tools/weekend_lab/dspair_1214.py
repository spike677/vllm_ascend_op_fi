"""Run the same 25-case command set from the ZIP on a private TP2 EP2 dummy."""
from micro_1214 import prepare,launch,pack,json,sys
from pack18 import ds as archive,FIELD,O
from v4_1214 import sha,ROOT
import zipfile,io

def build(model,rev):
    assert model=='v41' and rev.startswith('dspair-r')
    payload="""def run():
    from run17 import run as series
    series(call,save,'v41','micro41',2)
"""
    name,files=prepare(model,rev,payload)
    data=archive('v41')
    assert (FIELD/('v41-field18-'+sha(data)[:12]+'.zip')).read_bytes()==data
    check=json.loads((O/'review18'/('v41-nodevice-'+sha(data)[:12]+'.json')).read_bytes())
    assert check['status']=='PASSED' and check['zip_sha256']==sha(data)

    assert (ROOT/'.codex-tmp'/('v41-pair-dev-'+sha(data)[:12]+'.zip')).read_bytes()==data
    cmd=json.loads(files['launch.json'])
    for k in ('--max-model-len','--max-num-batched-tokens'):cmd[cmd.index(k)+1]='8192'
    cmd[cmd.index('--port')+1]='19793'
    cmd[cmd.index('--worker-extension-cls')+1]='increment_worker.Extension'
    files['launch.json']=pack(cmd)
    files['launch.sh']=b'export DCAT_INCREMENT=development\n'+files['launch.sh']
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for k in z.namelist():
            folder,n=k.split('/')
            if folder=='yellow-kit' and (n.endswith('.whl') or n in ('control.py','geometry.py','trial_worker.py','trial_worker41.py')):
                if n not in ('trial_worker.py','trial_worker41.py'):assert files.get(n,z.read(k))==z.read(k)
                files[n]=z.read(k)
            if folder=='increment' and n.endswith(('.py','.json')) and not n.startswith('test_'):
                files[n]=z.read(k)
    files['package.json']=pack(dict(package_sha256=sha(data),files={k:sha(b) for k,b in files.items() if k.endswith(('.whl','.py'))}))
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
