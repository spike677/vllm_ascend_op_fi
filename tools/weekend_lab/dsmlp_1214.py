"""TP2/EP2 independent fixture. Keep real-weight field code independent of fixture generation."""
from dsedge_1214 import build as initial,launch,D,pack,json,sys,replace,sha256

def build(model,rev):
    assert model=='v41' and rev.startswith('dsmlp-r')
    old,f=initial('v41','dsedge-r1')
    label=old.replace('dsedge-r1',rev)
    cmd=[k.replace(old,label) for k in json.loads(f['launch.json'])]
    cmd[cmd.index('--port')+1]='19794'
    f['launch.json']=pack(cmd)
    f['ds_mlp17.py']=(D/'ds_mlp17.py').read_bytes()
    h=sha256(f['ds_edge17.py']).hexdigest()
    s=f['ds_edge17.py'].decode()
    s=s[:s.index('def shared(')]+s[s.index('def inventory('):s.index('def install(')]
    s=replace(s,'torch.randint(-7,8','torch.randint(-63,64')
    s+="""
def fixture(g,d):
    from ds_mlp17 import nd
    gate,down=weights_like(g.weight,173),weights_like(d.weight,179)
    return gate,down,torch.full_like(g.weight_scale_fp32,1/128),torch.full_like(d.weight_scale,1/128)

def install(ev,pins,model,cfg,mode,live):
    if mode==33:
        assert not live
        inventory(ev,pins,model)
        return
    from ds_mlp17 import install as bound
    bound(ev,pins,model,mode,live,fixture)
"""
    f['ds_edge17.py']=s.encode()
    w=replace(f['routing_probe.py'].decode(),h,sha256(s.encode()).hexdigest())
    w=replace(w,'assert mode in (3,33)',f"""assert hashlib.sha256(Path('/evidence/ds_mlp17.py').read_bytes()).hexdigest()=='{sha256(f['ds_mlp17.py']).hexdigest()}'
                assert mode in (3,39,33)""")
    f['routing_probe.py']=w.encode()
    run=f['run_window.py'].decode()
    run=run.replace('mode==3 ','mode in (3,39) ').replace('mode==3:','mode in (3,39):')
    run=replace(run,'((3,64),(33,127)','((3,64),(39,64),(33,127)')
    f['run_window.py']=run.encode()
    f['fixture.json']=pack(dict(dummy_only=True,fixture_for=[3,39],seeds=[173,179],int8_range=[-63,63],
        scale=1/128,observe_only=[33,34],accumulator='modular_int16_reference_only',qualification_granted=False))
    for n,b in f.items():
        if n.endswith('.py'):compile(b,n,'exec')
    return label,f
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
