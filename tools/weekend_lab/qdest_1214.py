from qboundary_1214 import initial,launch,sys,json,pack,D,replace

def build(model,rev):
    assert rev.startswith('qdest-')
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd[cmd.index('--port')+1]='19676'
    files['launch.json']=pack(cmd)
    plan=json.loads(files['qkv-site.json'])
    plan.update(rows=[26],intervention='GBSA direct out private destination length128')
    files['qkv-site.json']=pack(plan)
    for f in ('qdest17.py','qspec17.py'):files[f]=(D/f).read_bytes()
    s=files['qkv17.py'].decode()
    s=replace(s,'            if mode==10:',"""            if mode==26:
                import qdest17
                qdest17.install(self.model_runner.model,ev,pins,action=='inject')
            elif mode==10:""")
    files['qkv17.py']=s.encode()
    request=json.loads(files['request.json'])
    request.pop('logprobs')
    request.update(prompt=([362,17,19,14]*32)[:127],add_special_tokens=False,ignore_eos=True)
    files['request.json']=pack(request)
    s=files['run_window.py'].decode()
    s=replace(s,"assert len(x['logprobs']['tokens'])==4","assert len(x['token_ids'])==4 and r['usage']['prompt_tokens']==127")
    files['run_window.py']=s.encode()
    for f,b in files.items():
        if f.endswith('.py'):compile(b,f,'exec')
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
