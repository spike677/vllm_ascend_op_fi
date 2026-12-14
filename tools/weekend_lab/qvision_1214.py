"""Independent Qwen4 real-weight multimodal profile, no deployment admission."""
from qkv_1214 import build as initial,launch,sys,json,pack,D,ROOT

def replace(raw,old,new):
    assert raw.count(old)==1
    return raw.replace(old,new)

def build(model,rev):
    assert rev.startswith('qvision-')
    sys.path.insert(0,str(ROOT))
    from tools.effect_visual_runner import fixture_images
    old,files,pin=initial(model,'qroles-r5')
    name=old.replace('qroles-r5',rev)
    cmd=json.loads(files['launch.json'].replace(old.encode(),name.encode()))
    cmd.remove('--language-model-only')
    cmd[cmd.index('--port')+1]='19669'
    cmd[cmd.index('--limit-mm-per-prompt')+1]='{"image":1,"video":0}'
    cmd.extend(['--mm-processor-cache-gb','0'])
    files['launch.json']=pack(cmd)
    plan=json.loads(files['qkv-site.json'])
    plan['rows']=[16,17,32]
    images,ids=fixture_images()
    plan['image']=ids[0]
    files['qkv-site.json']=pack(plan)
    files['qvision17.py']=(D/'qvision17.py').read_bytes()
    prompt=[dict(type='image_url',image_url=dict(url=images[0])),
            dict(type='text',text='What colors are visible? Reply with just the color names.')]
    files['request.json']=pack(dict(model='acceptance',messages=[dict(role='user',content=prompt)],
        max_tokens=4,ignore_eos=True,temperature=0,seed=42,logprobs=True,top_logprobs=5,return_token_ids=True,
        chat_template_kwargs=dict(enable_thinking=False)))
    s=files['run_window.py'].decode()
    s=replace(s,"call('/v1/completions',req,500)","call('/v1/chat/completions',req,500)")
    s=replace(s,"        save(label,r)\n        x,=r['choices']","""        save(label+'-chat',r)
        x,=r['choices']
        assert len(x['token_ids'])==4
        x=dict(text=x['message'].get('content') or '',token_ids=x['token_ids'],logprobs=x['logprobs'])
        x['logprobs']['tokens']=[t['token'] for t in x['logprobs']['content']]
        save(label,dict(choices=[x]))""")
    compile(s,'run_window.py','exec')
    files['run_window.py']=s.encode()
    worker=files['qkv17.py'].decode()
    worker=replace(worker,"            role_mode=mode in", """            import qvision17
            assert mode in (16,17,32)
            qvision17.inspect(self.model_runner.model)
            site=qvision17.SITE
            role_mode=mode in""")
    worker=replace(worker,'            if mode==10:',"""            if mode in (16,17,32):
                qvision17.install(self.model_runner.model,ev,pins,mode,action=='inject')
            elif mode==10:""")
    compile(worker,'qkv17.py','exec')
    files['qkv17.py']=worker.encode()
    return name,files,pin
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
