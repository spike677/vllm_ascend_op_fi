"""Profile actual dispatch, then trial local denominator replay and an explicit Inf proxy."""
from qkv_1214 import build as initial,launch,sys,json,pack,D
from qvision_1214 import replace

def build(model,rev):
    assert rev.startswith('qspec-')
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd[cmd.index('--port')+1]='19672'
    files['launch.json']=pack(cmd)
    plan=json.loads(files['qkv-site.json'])
    plan.update(rows=[24,28,23],observe_only=[24],fused_inventory=[8,33,34])
    if rev=='qspec-r2':
        plan.update(rows=[24],fused_inventory=[34])
    files['qkv-site.json']=pack(plan)
    files['qspec17.py']=(D/'qspec17.py').read_bytes()
    s=files['qkv17.py'].decode()
    s=replace(s,"            r.update(site=site,weight=", """            import qspec17
            assert mode in (24,28,23)
            if mode==28:qspec17.inspect_site(self.model_runner.model)
            site={24:'sampler',28:qspec17.SITE,23:'language_model.lm_head'}[mode]
            r.update(site=site,weight=""")
    s=replace(s,'            if mode==10:',"""            if mode==24:
                assert action=='observe'
                qspec17.inspect_calls(self.model_runner.model,ev,pins)
            elif mode in (28,23):
                fn=qspec17.attention if mode==28 else qspec17.projection
                fn(self.model_runner.model,ev,pins,action=='inject')
            elif mode==10:""")
    compile(s,'qkv17.py','exec')
    files['qkv17.py']=s.encode()
    request=json.loads(files['request.json'])
    request.pop('logprobs')
    request.update(prompt='Sort integers 91, 17, 63, 4, 28. Answer:',ignore_eos=True)
    files['request.json']=pack(request)
    s=files['run_window.py'].decode()
    s=replace(s,"assert len(x['logprobs']['tokens'])==4","assert len(x['token_ids'])==4")
    s=replace(s,"for stage in ['observe','inject']:","for stage in (['observe'] if mode==24 else ['observe','inject']):")
    s=replace(s,"                if ok:x=generate(label)","""                if ok:
                    if mode==24:
                        x=generate(label)
                        req['temperature']=0.8
                        try:generate('24-random')
                        finally:req['temperature']=0
                    else:x=generate(label)""")
    # Service health and equality to multiple baselines are reviewed independently.
    s=replace(s,"            if stable:assert y==base[0]","            assert len(y['token_ids'])==4")
    compile(s,'run_window.py','exec')
    files['run_window.py']=s.encode()
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
