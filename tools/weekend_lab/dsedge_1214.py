"""Developer-only W8A8 nonzero fixture and read-only boundary probes."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys
from qvision_1214 import replace
from hashlib import sha256

def build(model,rev):
    assert model=='v41' and rev.startswith('dsedge-r')
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--port')+1]='19792'
    cmd[cmd.index('--worker-extension-cls')+1]='routing_probe.Paths'
    for k in ('--max-model-len','--max-num-batched-tokens'):cmd[cmd.index(k)+1]='8192'
    run=RUN.replace('more_probe.py','routing_probe.py').replace("'more14'","'paths14'")
    run=replace(run,'{24:0,2:1,21:2}[mode]','0')
    run=replace(run,'for mode in (24,2,21):',"""for mode,size in ((3,64),(33,127),(33,511),(33,2303)):
        tokens=1 if mode==3 else 4""")
    run=replace(run,"prefix=str(mode)+'-'","prefix=str(mode if mode==3 else size+1)+'-'")
    run=replace(run,'range(64)','range(size)')
    run=replace(run,'max_tokens=1','max_tokens=tokens')
    run=replace(run,"['prompt_tokens']==64","['prompt_tokens']==size")
    run=replace(run,"['completion_tokens']==1","['completion_tokens']==tokens")
    run=replace(run,'assert len(t)==1','assert len(t)==tokens')
    run=replace(run,"in ('observe','inject'):","in (('observe','inject') if mode==3 else ('observe',)):")
    run=replace(run,"ok=len(sites)==1 and all(r['calls']==r['reads']==1 for r in closed)",
        """ok=len(sites)==1 and all(r['calls']==r['reads']>0 and not r.get('gap') for r in closed)
            if mode==3:ok=ok and all(r['calls']==r['gate_calls']==r['down_calls']==1 and r.get('delta',0)>0 for r in closed)""")
    files['ds_edge17.py']=(D/'ds_edge17.py').read_bytes()
    h=sha256(files['ds_edge17.py']).hexdigest()
    worker=replace((D/'routing_probe.py').read_text(),"assert mode in (22,3,13)",f"""assert hashlib.sha256(Path('/evidence/ds_edge17.py').read_bytes()).hexdigest()=='{h}'
                assert mode in (3,33)""")
    worker=replace(worker,'                install(ev,pins,self.model_runner.model,',"""                from ds_edge17 import install as trial
                trial(ev,pins,self.model_runner.model,""")
    files['fixture.json']=pack(dict(dummy_only=True,permanent_writes=False,rows=[3],seeds=[173,179],
                       weight_scale=1/128,observe_only=[33,34],capability_inherited=False,qualification_granted=False))
    files.update({'routing_probe.py':worker.encode(),'launch.json':pack(cmd),'run_window.py':controller(run)})
    for k,b in files.items():
        if k.endswith('.py'):compile(b,k,'exec')
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
