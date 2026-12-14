"""Separate evidence for lost alias updates and the 4096 entry table boundary."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys
from qvision_1214 import replace
from hashlib import sha256

def build(model,rev):
    assert model=='v41' and rev.startswith('dsrope-r')
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]='19786'
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    for k in ('--max-model-len','--max-num-batched-tokens'):cmd[cmd.index(k)+1]='8192'
    modes=(15,6)
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=replace(run,'{24:0,2:1,21:2}[mode]','0')
    run=replace(run,'for mode in (24,2,21):',f'for mode in {modes!r}:\n        size=64 if mode==15 else 4098')
    run=replace(run,'range(64)','range(size)')
    run=replace(run,"['prompt_tokens']==64","['prompt_tokens']==size")
    run=replace(run,'            if stage==\'observe\':',"""            ok=ok and all(r.get('alias') and r['seen']==r['scattered'] and r['mutated']>0
                       and r['scatter']==r['mla']==1 and not r.get('gap') for r in closed)
            if stage=='observe':""")
    worker=(D/'routing_probe.py').read_text()
    files['ds_rope17.py']=(D/'ds_rope17.py').read_bytes()
    h=sha256(files['ds_rope17.py']).hexdigest()
    worker=replace(worker,'mode in (22,3,13)',f'mode in {modes!r}')
    worker=replace(worker,'                install(ev,pins,self.model_runner.model,',f"""                from ds_rope17 import install as rope_install
                rope_install(ev,pins,self.model_runner.model,""")
    worker=replace(worker,"assert mode in "+repr(modes),f"""assert hashlib.sha256(Path('/evidence/ds_rope17.py').read_bytes()).hexdigest()=='{h}'
                assert mode in {modes!r}""")
    files.update({'routing_probe.py':worker.encode(),'launch.json':pack(cmd),'run_window.py':controller(run)})
    for k in ('routing_probe.py','ds_rope17.py','run_window.py'):compile(files[k],k,'exec')
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
