"""Read-only real-weight TP2 trial. Observe both sides of three decode boundaries."""
from qkv_1214 import build as initial,launch,sys,json,pack,D
from qvision_1214 import replace

def build(model,rev):
    assert rev.startswith('qboundary-')
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd[cmd.index('--port')+1]='19675'
    files['launch.json']=pack(cmd)
    plan=json.loads(files['qkv-site.json'])
    plan.update(rows=[33],observe_only=[33],check_boundaries=[128,512,2304],secondary=[8,26,34])
    files['qkv-site.json']=pack(plan)
    for f in ('qboundary17.py','qspec17.py'):files[f]=(D/f).read_bytes()
    s=files['qkv17.py'].decode()
    s=replace(s,'            if mode==10:',"""            if mode==33:
                import qboundary17
                assert action=='observe'
                qboundary17.install(self.model_runner.model,ev,pins)
            elif mode==10:""")
    files['qkv17.py']=s.encode()
    request=json.loads(files['request.json'])
    request.pop('logprobs')
    request.update(prompt='Sort integers 91, 17, 63, 4, 28. Answer:',ignore_eos=True)
    files['request.json']=pack(request)
    s=files['run_window.py'].decode()
    s=replace(s,"assert len(x['logprobs']['tokens'])==4","assert len(x['token_ids'])==4")
    s=replace(s,"    base=[generate('base'+str(i)) for i in range(3)]\n    stable=base[0]==base[1]==base[2]\n    for mode in plan['rows']:\n        prefix=str(mode)+'-'", """    mode=33
    for length in plan['check_boundaries']:
        prefix=str(length)+'-'
        req['prompt']=([362,17,19,14]*length)[:length-1]
        req['add_special_tokens']=False
        save(prefix+'request',req)
        base=[generate(prefix+'base')]
        stable=False""")
    s=replace(s,"for stage in ['observe','inject']:","for stage in ['observe']:")
    s=replace(s,"            if not hit:break","            assert all(not w.get('proof') for w in end)")
    files['run_window.py']=s.encode()
    for f,b in files.items():
        if f.endswith('.py'):compile(b,f,'exec')
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
