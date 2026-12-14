"""Keep the audited alias and threshold input intact; specialize the same observer for a one-row read."""
from dsrope_1214 import build as prior,sha256,replace,pack,controller,json,sys,launch

def build(model,rev):
    assert model=='v41' and rev.startswith('dsrow-r')
    name,f=prior(model,'dsrope-r2')
    label=name.replace('dsrope-r2',rev)
    cmd=[s.replace(name,label) for s in json.loads(f['launch.json'])]
    cmd[cmd.index('--port')+1]='19789'
    for k in ('--max-model-len','--max-num-batched-tokens'):cmd[cmd.index(k)+1]='2048'
    f['launch.json']=pack(cmd)
    run=f['run_window.py'].decode().replace(name,label)
    run=replace(run,'for mode in (15, 6):','for mode in (22,):')
    run=replace(run,'size=64 if mode==15 else 4098','size=64')
    f['run_window.py']=run.encode()
    v=f['ds_rope17.py']
    s=v.decode()
    a,b=s.index('    if mode==15:'),s.index('    return x,co,si')
    s=s[:a]+"""    assert mode==22 and x.shape[0]==64
    co,si=c.clone(),s.clone()
    co[63]=c[62]
    si[63]=s[62]
"""+s[b:]
    s=replace(s,'mode in (15,6)','mode==22')
    s=replace(s,'n=64 if mode==15 else 4098','n=64')
    s=replace(s,'if mode==6:', 'if mode==22:')
    s=s.replace('(0,1,4095,4096,4097)','(61,62,63)').replace('(4095,4096,4097)','(61,62,63)').replace('[:4096]','[:63]')
    s=replace(s,'digest(y[:-2])','digest(y[:-1])')
    f['ds_rope17.py']=s.encode()
    w=replace(f['routing_probe.py'].decode(),'assert mode in (15, 6)','assert mode==22')
    f['routing_probe.py']=replace(w,sha256(v).hexdigest(),sha256(s.encode()).hexdigest()).encode()
    for k in ('routing_probe.py','ds_rope17.py','run_window.py'):compile(f[k],k,'exec')
    return label,f
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
