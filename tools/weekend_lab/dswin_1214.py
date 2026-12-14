"""V4.1 quantized dummy path with the unchanged 4-layer mapping. No registrations."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys
from qvision_1214 import replace

def build(model,rev):
    assert model=='v41' and rev.startswith('dswin-r')
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]='19782'
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    modes=(14,40,41) if rev=='dswin-r3' else (20,14,40,41,37)
    files['qround17.py']=(D/'qround17.py').read_bytes()
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=replace(run,'{24:0,2:1,21:2}[mode]','0')
    run=replace(run,'for mode in (24,2,21):',f'for mode in {modes!r}:')
    worker=(D/'routing_probe.py').read_text()
    worker=replace(worker,'mode in (22,3,13)',f'mode in {modes!r}')
    worker=replace(worker,'                install(ev,pins,self.model_runner.model,',"""                from ds_cache17 import install as cache_install
                cache_install(ev,pins,self.model_runner.model,""")
    files['ds_cache17.py']=(D/'ds_cache17.py').read_bytes()
    worker=replace(worker,"assert mode in "+repr(modes),"""assert hashlib.sha256(Path('/evidence/ds_cache17.py').read_bytes()).hexdigest()=="""+repr(__import__('hashlib').sha256(files['ds_cache17.py']).hexdigest())+"""
                assert mode in """+repr(modes))
    files.update({'routing_probe.py':worker.encode(),'launch.json':pack(cmd),
                  'run_window.py':controller(run)})
    for k in ('routing_probe.py','ds_cache17.py','run_window.py'):compile(files[k],k,'exec')
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
