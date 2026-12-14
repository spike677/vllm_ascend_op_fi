from more_1214 import RUN,original,launch,D,pack,controller,json,sys
from qvision_1214 import replace
from hashlib import sha256

def build(model,rev):
    assert model=='v41' and rev.startswith(('dsdest-r','dsmass-r'))
    mode=28 if rev.startswith('dsmass-') else 26
    module='ds_mass17' if mode==28 else 'ds_dest17'
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]='19788' if rev.startswith('dsmass-') and rev!='dsmass-r1' else '19787'
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=replace(run,'{24:0,2:1,21:2}[mode]','0')
    run=replace(run,'for mode in (24,2,21):',f'for mode in ({mode},):')
    worker=(D/'routing_probe.py').read_text()
    files[module+'.py']=(D/(module+'.py')).read_bytes()
    h=sha256(files[module+'.py']).hexdigest()
    worker=replace(worker,'mode in (22,3,13)',f'mode=={mode}')
    worker=replace(worker,'                install(ev,pins,self.model_runner.model,',f'''                from {module} import install as destination
                destination(ev,pins,self.model_runner.model,''')
    worker=replace(worker,f"assert mode=={mode} and action",f'''assert hashlib.sha256(Path('/evidence/{module}.py').read_bytes()).hexdigest()=='{h}'
                assert mode=={mode} and action''')
    files.update({'routing_probe.py':worker.encode(),'launch.json':pack(cmd),'run_window.py':controller(run)})
    for k in ('routing_probe.py',module+'.py','run_window.py'):compile(files[k],k,'exec')
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
