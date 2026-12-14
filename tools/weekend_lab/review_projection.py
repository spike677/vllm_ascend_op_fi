"""Derive local development receipts from verified, closed archives, including failed controls."""
from v4_1214 import BASE,OUT,sha,pack,sys,json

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
    build={k:v for k,v in sums.items() if k.endswith('.whl') or k in
          ('projection_probe.py','address_ranges.py','service.sh','config.json','quant_model_description.json')}
    identity=sha(pack(dict(image=plan['image'],files=build,arguments=args)))
    result=dict(model=model,window=name,identity=identity,image=plan['image'],args=args,build=build,closed=True,
                elapsed=state['elapsed'],input_sha256=sha(raw),qualification_granted=False,
                manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),accepted=[],scope='TP2 EP2 dummy B1 prefill',
                history={},failures=[])
    for stage in ('observe','inject'):
        if stage+'-close.json' in sums:result['history'][stage]=load(stage+'-close')
    if state['phase']=='FINISHED':
        req=load('request')
        assert len(req['prompt'])==64 and req['max_tokens']==1
        ids={r['rank']:r['pid'] for r in load('initial')}
        assert sorted(ids)==[0,1] and len(set(ids.values()))==2
        def tokens(k):
            reply=load(k)
            assert reply['usage']['prompt_tokens']==64 and reply['usage']['completion_tokens']==1
            return reply['choices'][0]['token_ids']
        assert tokens('base')==tokens('repeat')==tokens('observe')==tokens('observe-after')==tokens('inject-after')
        sites=set()
        for stage in ('observe','inject'):
            for event in ('arm','close','audit'):
                values=load(stage+'-'+event)
                assert len(values)==2 and {w['rank']:w['pid'] for w in values}==ids
                for w in values:
                    assert 'error' not in w and w['tp']==w['ep']==[0,1]
                    if event=='audit':
                        assert w['idle']
                        continue
                    sites.add(w['site'])
                    assert w['owner']==name+'-'+stage and w['name']=='b3.row23.nonfinite_projection'
                    if event=='arm':continue
                    assert w['restored'] and not w['failed'] and w['calls']==w['matched']==1
                    assert w['original_finite'] and len(w['consumers'])==1 and w['shapes']==[[64,w['weight'][1]]]
                    if stage=='observe':assert w['consumer_finite'] and w['writes']==w['changed']==0
                    else:assert w['reads']==w['writes']==w['changed']==1 and w['written_inf'] and w['consumer_inf']
        assert len(sites)==1 and next(iter(sites)).endswith('.mlp.shared_experts.down_proj')
        result.update(accepted=['b3.row23.nonfinite_projection'],exact=True,token_change=tokens('base')!=tokens('inject'),
                      site=next(iter(sites)),position=[63,0],owner_pid=ids,audit='idle')
    else:
        result['failures'].append(dict(stage='inject' if 'inject-arm.json' in sums else 'observation',
            archive=name+'/failure.txt',reason=(p/'failure.txt').read_text()[-1200:]))
    folder=OUT/'local-trials'
    folder.mkdir(exist_ok=True)
    f=folder/(name+'.json')
    if f.exists():assert f.read_bytes()==pack(result)
    else:f.write_bytes(pack(result))
    print(name,result['accepted'],result['elapsed'],result['manifest_sha256'])

if __name__=='__main__':review(*sys.argv[1:])
