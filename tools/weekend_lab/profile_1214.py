"""Local profile preflight; use only after card coordination, one bounded service at a time."""
import base64,json,sys,tempfile
from micro_1214 import prepare
from component_1214 import fixture
from survey_1214 import build,overlay
from v4_1214 import ROOT,OUT,controller,sha,pack,launch,Path
sys.path.insert(0,str(ROOT))
from dcatpfi_tools.position_profiles import request
from tools.effect_visual_runner import fixture_images

RUN="""def run():
    from position_profiles import ordered,compare
    def capture(stage,label):
        assert not call('/is_paused')['is_paused']
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        rows=call('/collective_rpc',dict(method='census14',args=[stage],timeout=360),400)['results']
        save(label+'-'+stage,rows)
        assert len(rows)==2 and sorted(r['rank'] for r in rows)==[0,1]
        assert all(not r.get('error') and r['geometry']['world']==2 for r in rows)
        if stage=='end':
            assert all(r['detached'] and r['events'] for r in rows)
            assert sorted((r['rank'],r['pid']) for r in rows)==identity
        assert call('/resume',{})['status']=='resumed'
        return sorted((r['rank'],r['pid']) for r in rows)
    results={}
    for spec in json.loads(Path('requests.json').read_bytes()):
        label=spec['profile']
        def generate(phase):
            rsp=call(spec['route'],spec['body'],600)
            save(label+'-'+phase,rsp)
            return ordered(rsp,spec['expected'])
        generate('warm')
        base,repeat=generate('base'),generate('repeat')
        identity=capture('start',label)
        try:seen=generate('observed')
        finally:capture('end',label)
        after=generate('unbound')
        call('/health')
        results[label]=compare(base,repeat,seen,after)
        save(label+'-comparison',results[label])
        assert results[label]['verdict']=='EXACT',results[label]
    save('profile-comparisons',results)
"""

def image_request(model,context,image=None):
    if image:return request('vision',model,max_seqs=1,context=context,image=image,image_limit=1)
    data=base64.b64decode(fixture_images()[0][0].split(',')[1])
    assert sha(data)=='ff724b9768113616b5f6265d58b92706c19ab397dcd6128f08b682074e3c66b8'
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'fixture.png'
        path.write_bytes(data)
        return request('vision',model,max_seqs=1,context=context,image=path,image_limit=1)


def add_tokenizer(files):
    cfg=json.loads(files['config.json'])
    tok=json.loads(files['tokenizer.json'])
    sentinel='<｜deepseek_image｜>'
    key=cfg['image_token_id']
    assert key==129264 and cfg['vision_config']['num_hidden_layers']==32
    vocab=tok['model']['vocab']
    assert vocab.pop('word'+str(key))==key
    vocab[sentinel]=key
    tok['added_tokens']=[dict(id=key,content=sentinel,special=True,single_word=False,
                              lstrip=False,rstrip=False,normalized=False)]
    files['tokenizer.json']=pack(tok)
    meta=json.loads(files['tokenizer_config.json'])
    meta.update(additional_special_tokens=[sentinel],chat_template=
        "{% for message in messages %}{{ message['content'] }}{% endfor %}")
    files['tokenizer_config.json']=pack(meta)


def project(model,mode,rev='r1',image=None):
    rev='profile-'+mode+'-'+rev
    pin=None
    if model in ('q38','q4'):
        name,files,pin=build(model,rev)
    elif model=='v41':
        # Same one-Engram remap as the previously validated component window.
        name,files=fixture(rev)
    else:
        assert model=='v4'
        name,files=prepare(model,rev,RUN)
        cfg=json.loads(files['config.json'])
        cfg.update(num_hidden_layers=5)
        base=ROOT/'.codex-tmp/ds14/v4-0731'
        c=json.loads((base/'config.json').read_bytes())
        cfg['compress_ratios']=c['compress_ratios'][:5]
        assert cfg['num_hash_layers']==3 and len(cfg['compress_ratios'])==5
        q=json.loads(files['quant_model_description.json'])
        q.update({k:v for k,v in json.loads((base/'quant_model_description.json').read_bytes()).items()
                  if k.startswith('layers.4.')})
        assert sum(k.startswith('layers.4.ffn.experts.') and k.endswith('.weight') for k in q)==768
        files.update({'config.json':pack(cfg),'quant_model_description.json':pack(q)})
    cmd=json.loads(files['launch.json'])
    def value(k):return cmd[cmd.index('--'+k)+1]
    def setopt(k,v):
        if '--'+k in cmd:cmd[cmd.index('--'+k)+1]=v
        else:cmd.extend(['--'+k,v])
    setopt('worker-extension-cls','dcatpfi_tools.discover_worker.Discovery')
    files['position_profiles.py']=(ROOT/'dcatpfi_tools/position_profiles.py').read_bytes()
    if not pin:
        sources={'dcatpfi_tools/'+k+'.py':(ROOT/'dcatpfi_tools'/(k+'.py')).read_bytes()
            for k in ('address_ranges','position_groups','position_products','position_paths','discover_worker')}
        files['dcat_discovery-0.1-py3-none-any.whl']=overlay(sources)
        files['launch.sh']=files['launch.sh'].replace(b'cd /tmp',
            b'export DCAT_POSITION_ADMIN=discover\ncd /tmp\npython -m pip install --no-index --no-deps --no-compile /evidence/dcat_discovery*.whl')
    model_id=value('served-model-name')
    ctx=int(value('max-model-len'))
    if mode=='vision':
        if model=='v4':raise ValueError('ARTIFACT_NO_VISION')
        for key in ('--skip-tokenizer-init','--language-model-only'):
            if key in cmd:cmd.remove(key)
        setopt('limit-mm-per-prompt','{"image":1,"video":0}')
        if model=='v41':
            add_tokenizer(files)
            setopt('chat-template-content-format','string')
        prompts=[image_request(model_id,ctx,image)]
    else:
        assert mode in ('paths','position')
        if mode=='position':
            setopt('max-model-len','8192')
            setopt('max-num-batched-tokens','8192')
            ctx=8192
        if int(value('max-num-seqs'))<2:setopt('max-num-seqs','2')
        prompts=[request(k,model_id,max_seqs=int(value('max-num-seqs')),context=ctx)
            for k in (('p4095','p4096','p4097') if mode=='position' else ('text','random','batch','before','edge','cross','long'))]
    files.update({'launch.json':pack(cmd),'run_window.py':controller(RUN),'requests.json':pack(prompts)})
    compile(files['run_window.py'],'run_window.py','exec')
    if not pin:
        assert b'VLLM_SERVER_DEV_MODE=1' in files['launch.sh']
        if model=='v41':assert json.loads(files['config.json'])['text_config']['engram_layer_ids']==[0]
    return name,files,pin


def preview():
    result={}
    for model in ('q4','q38','v41','v4'):
        for profile in ('paths','vision','position'):
            if profile=='vision' and model=='v4':continue
            name,f,pin=project(model,profile)
            cmd=json.loads(f['launch.json'])
            result[name]=dict(executed=False,pin=pin,launch_sha256=sha(f['launch.json']),
              config_sha256=sha(f['config.json']) if not pin else None,worker_sha256=sha(f['dcat_discovery-0.1-py3-none-any.whl']),
              profiles=[dict(name=r['profile'],route=r['route'],inputs=r['inputs'],expected=r['expected'])
                        for r in json.loads(f['requests.json'])],
              model_arguments=cmd[cmd.index('--tensor-parallel-size'):])
            print(name,len(result[name]['profiles']))
    (OUT/'profile-preflight.json').write_bytes(pack(result))


if __name__=='__main__':
    if len(sys.argv)==1:preview()
    else:
        import argparse
        p=argparse.ArgumentParser()
        for key in ('model','profile','rev'):p.add_argument(key)
        p.add_argument('--image')
        p.add_argument('--start',action='store_true')
        args=p.parse_args()
        if args.start and sys.argv[-1]!='--start':p.error('--start must be last')
        launch(*project(args.model,args.profile,args.rev,args.image))
