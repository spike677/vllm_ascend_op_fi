"""Read raw rank evidence for per-site development only."""
from v4_1214 import BASE,OUT,sha,pack,sys,json
NAMES={24:'b3.row24.sampling_noise_bias',2:'b3.row2.weight_requant',21:'b3.row21.weight_scale_corruption'}

ROUTES={22:'ds.row22.rotary_q_previous',3:'ds.row3.shared_activation_precision',13:'ds.row13.router_quant_noise'}
INDEXER={2:'ds.row2.indexer_requant',21:'ds.row21.indexer_scale'}
MODES={**NAMES,**ROUTES}
READERS={2:('npu_quant_matmul',),21:('npu_quant_matmul',),24:('aten::div_',),
    22:('inplace_partial_rotary_mul',),3:('npu_quant_matmul','down_proj.forward'),
    13:('_select_experts -> quant_method.apply',)}

def validate_path(r,mode):
    assert len(r['consumers'])==1 and r['consumers'][0] in READERS[mode]
    if mode in (13,3,22):
        assert r['before'] and (r['phase']=='observe' or r['written']!=r['before'])
    if mode==22:
        assert (r['destination'],r['donor'])==(63,62) and r['rotated']>0
        assert r['reader_input']==r.get('written',r['before'])
    elif mode==13:
        assert r['hash_routing'] is False and r['producer']==r['selected_input']
        assert r['selection']==[r['score_shape'][0],r['topk']] and r['ids'] and r['weights']
    elif mode==3:
        assert ('fused' in r['paths'] or 'unfused' in r['paths']) and '.shared_experts.' in r['site']
    elif mode==2 and 'changed_sha256' in r:
        assert r['layout']=='NZ_INT8_FULL_NO_PADDING'
        assert r['changed_sha256']!=r['bytes_check'][0]['before_sha256']

def review(model,rev):
    name='dcat-blue-1214-'+model+'-'+rev
    p=BASE/name
    def load(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=load('SHA256SUMS')
    state=load('state')
    assert state['closed'] and model in ('v4','v41')
    assert all(sha((p/f).read_bytes())==h for f,h in sums.items())
    raw=(OUT/(name+'-input.json')).read_bytes()
    plan=json.loads(raw)
    assert all(sums[k]==h for k,h in plan['files'].items())
    cmd=load('launch')
    assert cmd[cmd.index('--entrypoint')+2]==plan['image']
    args=cmd[cmd.index('--tensor-parallel-size'):]
    build={k:sums[k] for k in plan['files'] if k not in ('launch.json','run_window.py','card_scan.py','p3_docker_inventory.py')}
    identity=sha(pack(dict(image=plan['image'],files=build,arguments=args)))
    result=dict(model=model,window=name,identity=identity,image=plan['image'],args=args,build=build,closed=True,
                elapsed=state['elapsed'],input_sha256=sha(raw),qualification_granted=False,
                manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),accepted=[],scope='TP2 EP2 dummy B1 one token',
                proofs={},failures=[])
    if state['phase']!='FINISHED':
        result['failures'].append(dict(name='window',stage='window',archive=name+'/failure.txt',reason=(p/'failure.txt').read_text()[-720:]))
    ids={}
    for mode,key in (ROUTES if rev.startswith('routing-') else NAMES).items():
        def read(s):return load(str(mode)+'-'+s)
        if f'{mode}-inject-result.json' not in sums or not read('inject-result')['ok']:
            if f'{mode}-failure.json' in sums:
                result['failures'].append(dict(name=key,stage=str(mode),archive=name,reason=read('failure')))
            continue
        req=read('request')
        assert len(req['prompt'])==64 and req['max_tokens']==1 and req['seed']==42
        assert req['temperature']==int(mode==24)
        def tokens(k):
            reply=read(k)
            assert reply['usage']['prompt_tokens']==64 and reply['usage']['completion_tokens']==1
            t=reply['choices'][0]['token_ids']
            assert len(t)==1
            return t
        assert tokens('base')==tokens('repeat')==tokens('observe')==tokens('observe-after')==tokens('inject-after')
        assert read('observe-result')['ok']
        sites=set()
        for stage in ('observe','inject'):
            for event in (stage,'close','audit'):
                values=read(stage+'-'+event)
                assert sorted(r['rank'] for r in values)==[0,1]
                for r in values:
                    assert ids.setdefault(r['rank'],r['pid'])==r['pid']
                    assert 'error' not in r and r['tp']==r['ep']==[0,1]
                    if event=='audit':
                        assert r['idle']
                        continue
                    sites.add(r['site'])
                    assert r['owner']==name+'-'+str(mode)+'-'+stage and r['mode']==mode and r['phase']==stage
                    if event=='close':
                        assert r['restored'] and r['reads']==r['calls']==1
                        validate_path(r,mode)
                        if stage=='observe':assert r['writes']==r['changed']==0 and not r['bytes_check']
                        else:
                            assert r['writes']==1 and r['changed']>0 and len(r['bytes_check'])=={2:1,21:2}.get(mode,0)
                            assert all(x['bytes']>0 and x['before_sha256']==x['restored_sha256'] for x in r['bytes_check'])
        if mode==22:
            observed={r['rank']:r for r in read('observe-close')}
            for row in read('inject-close'):
                base=observed[row['rank']]
                assert base['input_sha']==row['input_sha'] and base['before']==row['before']
                assert base['output_sha']!=row['output_sha']
        assert len(sites)==1 and len(set(ids.values()))==2
        if '.indexer.wq_b.' in next(iter(sites)):key=INDEXER[mode]
        result['proofs'][key]=dict(site=next(iter(sites)),observe=read('observe-close'),inject=read('inject-close'),
            exact=True,base=tokens('base'),fault=tokens('inject'),after=tokens('inject-after'),audit='idle')
        result['accepted'].append(key)
    result['owner_pid']=ids
    f=OUT/'local-trials'/(name+'.json')
    if f.exists():assert f.read_bytes()==pack(result)
    else:f.write_bytes(pack(result))
    print(name,result['accepted'],result['elapsed'],result['manifest_sha256'],str(result['failures'])[:290])

if __name__=='__main__':review(*sys.argv[1:])
