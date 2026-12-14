"""Blue only, separate model-specific development verification. No product registration."""
from v4_1214 import BASE,OUT,ROOT,D,sha,pack,controller,launch,sys,json
from q4_preflight import resolve_int8
RUN="""def run():
    plan=json.loads(Path('qkv-site.json').read_bytes())
    actual=json.loads(Path('installed-identity.json').read_bytes())
    assert all(actual[k]==v for k,v in plan['identity'].items())
    pin=hashlib.sha256(Path('qkv17.py').read_bytes()).hexdigest()
    ids={}
    def invoke(label,action):
        rows=call('/collective_rpc',dict(method='qkv17',args=[action,mode,owner,pin],timeout=150),180)['results']
        save(label,rows)
        assert sorted(w['rank'] for w in rows)==[0,1]
        for w in rows:assert ids.setdefault(w['rank'],w['pid'])==w['pid']
        return rows
    def pause():
        assert not call('/is_paused')['is_paused']
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
    def resume():
        assert call('/resume',{})['status']=='resumed'
    def idle(label):
        a=invoke(label,'audit')
        assert all(w.get('idle') and not w.get('error') for w in a)
    def generate(label):
        r=call('/v1/completions',req,500)
        save(label,r)
        x,=r['choices']
        assert len(x['logprobs']['tokens'])==4
        return x
    req=json.loads(Path('request.json').read_bytes())
    generate('warm')
    base=[generate('base'+str(i)) for i in range(3)]
    stable=base[0]==base[1]==base[2]
    for mode in plan['rows']:
        prefix=str(mode)+'-'
        if mode==6:
            assert mode==plan['rows'][-1]
            req['prompt']=req['prompt']*2
            save('long-request',req)
            base=[generate('long-base'+str(i)) for i in range(3)]
            stable=base[0]==base[1]==base[2]
        owner=name+'-'+prefix+'preflight'
        save('state',dict(phase=prefix+'preflight'))
        pause()
        idle(prefix+'before')
        checks=invoke(prefix+'preflight','preflight')
        resume()
        if any(w.get('error') for w in checks):
            save(prefix+'refusal',dict(state_unchanged=True,details=checks))
            continue
        assert len({w['site'] for w in checks})==1
        for stage in ['observe','inject']:
            label=prefix+stage
            owner=name+'-'+label
            save('state',dict(phase=label))
            pause()
            arm=invoke(label+'-arm',stage)
            ok=not any(w.get('error') for w in arm)
            if ok:resume()
            try:
                if ok:x=generate(label)
            finally:
                if ok:pause()
                end=invoke(label+'-close','close')
                assert all(w.get('restored') or w.get('unchanged') for w in end)
                idle(label+'-audit')
                resume()
            y=generate(label+'-health')
            call('/health')
            if stable:assert y==base[0]
            if not ok:
                save(prefix+'refusal',dict(phase=stage,details=arm))
                break
            own=[w for w in end if not w.get('non_owner')]
            assert len(own)==(1 if mode==12 else 2)
            assert all(not w['writes'] and not w['reads'] and not w['proof'] for w in end if w.get('non_owner'))
            hit=all(w['calls']>0 and w['reads']>0 for w in own)
            if stage=='observe':
                assert all(not w['changed'] and not w['writes'] for w in end)
                if mode in (9,11,31,37,20):hit=hit and all(any(t['dynamic'] for t in w['steps']) for w in end)
            else:
                hit=hit and all(w['writes']>0 and w['changed']>0 for w in own)
                for w in own:
                    assert len(w['proof']) in {2:(1,),12:(1,),21:(1,2)}.get(mode,(0,))
                    assert all(h['before_sha256']==h['restored_sha256'] for h in w['proof'])
            save(label+'-comparison',dict(hit=hit,baseline_stable=stable,exact=y==base[0],
                text_restored=y['text']==base[0]['text'],text_changed=x['text']!=base[0]['text'],
                rank_ids=ids,qualification_granted=False))
            if not hit:break
"""

def build(model,rev):
    assert model=='q4'
    source=BASE/'dcat-blue-1214-q4-qproduct-r4'
    survey=BASE/'dcat-blue-1214-q4-survey-r4'
    def data(folder,k):
        b=(folder/k).read_bytes()
        assert sha(b)==json.loads((folder/'SHA256SUMS.json').read_bytes())[k]
        return b
    observed=data(survey,'census14-end.json')
    site=resolve_int8(json.loads(observed))
    old=json.loads(data(source,'installed-identity.json'))
    ident={k:old[k] for k in ('model_artifact_manifest_sha256','source_manifest_sha256','software')}
    assert ident['model_artifact_manifest_sha256']==json.loads(data(survey,'installed-identity.json'))['model_artifact_manifest_sha256']
    name='dcat-blue-1214-q4-'+rev
    cmd=[x.replace(source.name,name) for x in json.loads(data(source,'launch.json'))]
    cmd[cmd.index('--worker-extension-cls')+1]='qkv17.QKV'
    script=data(source,'service.sh').replace(b'cd /tmp',b'export DCAT_POSITION_ADMIN=qkv17 PYTHONPATH=/evidence:$' +b'{PYTHONPATH:-}\ncd /tmp')
    script=script.replace(b'dcatpfi_tools.b3_serve',b'vllm.entrypoints.openai.api_server')
    assert b'VLLM_SERVER_DEV_MODE=1' in script
    plan=dict(site=site,rows=[2,21,9,11,31,37,20],identity=ident,census=sha(observed),qualification_granted=False)
    files={f:(D/f).read_bytes() for f in ('projection_probe.py','routing_probe.py','more_probe.py','qkv17.py','process17.py')}
    files.update({'validation.json':data(source,'validation.json'),'request.json':data(source,'request.json'),
        'address_ranges.py':(ROOT/'dcatpfi_tools/address_ranges.py').read_bytes(),'launch.json':pack(cmd),
        'launch.sh':script,'run_window.py':controller(RUN),'qkv-site.json':pack(plan)})
    if rev.startswith('qroles-'):
        plan['rows']=[3,12,18,19,22,30,14,40,41,39,6]
        files['qcache17.py']=(D/'qcache17.py').read_bytes()
        if rev.startswith('qroles-r') and int(rev.split('-r')[-1])>=3:
            plan['rows']=[2,21,9,11,31,37,20]+plan['rows']
            if int(rev.split('-r')[-1])>=4:
                plan['rows'].insert(2,13)
                files['qflow17.py']=(D/'qflow17.py').read_bytes()
            files['launch.sh']=b'export PYTHONFAULTHANDLER=1\n'+script
        files['qkv-site.json']=pack(plan)
        files['qroles17.py']=(D/'qroles17.py').read_bytes()
        files['request.json']=pack(dict(json.loads(files['request.json']),return_token_ids=True))
    print(site)
    return name,files,ident['source_manifest_sha256']
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
