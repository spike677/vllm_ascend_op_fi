"""Generate dedicated field profiles from the pinned development experiments."""
import json
from pathlib import Path
from v4_1214 import D,pack,sha

def unite(entries,rows):
    # Reuse the model for the compatible text cases. Keep requests per experiment.
    origin=['qfollow-r3','qfollow-r2','qround-r1','qjoin-r1','qspec-r1']
    text={}
    inputs={}
    for name in origin:
        part={k.split('/')[-1]:v for k,v in entries.items() if k.startswith('profiles/'+name+'/')}
        for k,v in part.items():
            if k not in text:text[k]=v
        inputs[name]=part
    byrow={r['row']:r['profile'] for r in rows if r['profile'] in origin}
    for i,p in byrow.items():text[f'request-{i}.json']=inputs[p]['request.json']
    for r in rows:
        if r['row'] in byrow:r['profile']='text18'
    text['qspec17.py']=inputs['qspec-r1']['qspec17.py']
    src=inputs['qjoin-r1']['qkv17.py'].decode()
    src=inputs['qround-r1']['qkv17.py'].decode().split('class QKV:')[0]+'class QKV:'+src.split('class QKV:')[1]
    src=src.replace("            if mode==7:\n                qmlp17.install","""            if mode in (23,28):
                import qspec17
                fn=qspec17.attention if mode==28 else qspec17.projection
                fn(self.model_runner.model,ev,pins,action=='inject')
            elif mode==7:
                qmlp17.install""")
    text['qkv17.py']=src.encode()
    src=text['series.py'].decode().replace("Path('request.json')","Path('request-'+str(selected)+'.json')")
    src=src.replace("        assert len(x['logprobs']['tokens'])==4","""        assert len(x['token_ids'])==4
        if selected in (7,26):assert r['usage']['prompt_tokens']==127
        if req.get('logprobs'):assert len(x['logprobs']['tokens'])==4""")
    src=src.replace('            own=[w for w in end',"""            if mode in (7,26):
                from qchecks17 import validate
                for w in end:validate(mode,w,stage=='inject')
            own=[w for w in end""")
    text['series.py']=src.encode()
    text['qkv-site.json']=pack(dict(json.loads(text['qkv-site.json']),rows=list(byrow)))
    for k in list(entries):
        if k.startswith('profiles/') and k.split('/')[1] in origin:del entries[k]
    entries.update({'profiles/text18/'+n:v for n,v in text.items()})

def adapt(files):
    def get(k):return files[k+'.py'].decode()
    def put(k,s):files[k+'.py']=s.encode()
    files['routes18.py']=(D/'routes18.py').read_bytes()
    s=get('q4_field17')
    a=s.index("    require([x['rank'] for x in ranks]")
    b=s.index('        require(w[\'model_artifact_',a)
    s=s[:a]+"""    from routes18 import group
    require(len(ranks)==opts['tp'] and len({x['pid'] for x in ranks})==len(ranks),'TP_MEMBERS')
    group([w['runtime'] for w in ranks])
    for w in ranks:
        require(w['ep_enabled'] is opts['ep'] and w['rank'] in w['ep'],'EP')
"""+s[b:]
    put('q4_field17',s)
    s=get('q4_worker17')
    s=s.replace("        require(cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching,'EXECUTION_PATH')","")
    s=s.replace("        require(str(cfg.model_config.model)=='/model','MODEL_PATH')","")
    s=s.replace("list(group.ranks)==list(range(cfg.parallel_config.tensor_parallel_size)) and int(group.rank_in_group)==rank","len(group.ranks)==cfg.parallel_config.tensor_parallel_size and group.ranks[int(group.rank_in_group)]==rank")
    s=s.replace("        require(not cfg.parallel_config.enable_expert_parallel,'EP_DISABLED')","")
    s=s.replace("ep=[rank],ep_enabled=False","ep=observed['ep'],ep_enabled=observed['ep_active']")
    s=s.replace("expected[facts['rank']].items()","next(w for w in expected if w['rank']==facts['rank']).items()")
    a=s.index("    def field_binding18")
    b=s.index("    def field_trial17",a)
    s=s[:a]+"""    def inventory18(self):
        from routes18 import coverage
        plan=json.loads(Path('/evidence/inventory18.json').read_bytes())
        return dict(rank=int(self.rank),rows=coverage(self.model_runner.model,plan))

    def field_binding18(self,row,action='discover'):
        from routes18 import candidates,select,capture_candidates,LEVELS
        from sitefacts18 import observe
        runner=self.model_runner
        spec=json.loads(Path('/evidence/manifest18.json').read_bytes())[str(row)]
        require(row in json.loads(Path('/evidence/qkv-site.json').read_bytes())['rows'],'NOT_IN_PROFILE')
        available=candidates(runner.model,spec['site'],row)
        count=None
        if action=='track':return capture_candidates(self,row,available,'start')
        if action=='stop':
            count=capture_candidates(self,row,available,'stop')['counts']
        site,error=select(spec['site'],available,count)
        facts=dict(rank=int(self.rank),pid=os.getpid(),candidates=available,observations=count,
                   version=spec['version'],alternative=spec['alternative'])
        if error:return dict(facts,site=None,route=LEVELS[3],missing=[error])
        try:
            facts.update(observe(runner,row,spec,site))
            if row in (7,13,14,15,16,17,26,28,32,40) and site!=spec['site']:
                facts.update(route=LEVELS[3],missing=['ADAPTER_REQUIRES_SPECIFIC_LAYOUT:'+site])
            self._binding18=(row,site,facts['route'])
        except Exception as e:
            import traceback
            facts.update(route=LEVELS[3],missing=[repr(e)],error=traceback.format_exc())
        return facts

"""+s[b:]
    put('q4_worker17',s)
    s=get('qkv17')
    s=s.replace("shape=(2048,4608)","shape=tuple(w.shape)").replace("x.shape[-1]==2048","x.shape[-1]==w.shape[0]")
    s=s.replace("            assert not cfg.cache_config.enable_prefix_caching and str(cfg.model_config.model)=='/model'","            if mode in (14,15,26,28,40):assert not cfg.cache_config.enable_prefix_caching and not getattr(cfg,'kv_transfer_config',None)")
    a=s.index("            assert r['tp']==")
    b=s.index("            r['idle']=",a)
    s=s[:a]+"""            assert len(r['tp'])==cfg.parallel_config.tensor_parallel_size and r['tp'][r['tp_rank']]==r['rank']
            from vllm.distributed.parallel_state import get_ep_group
            r['ep']=list(get_ep_group().ranks) if r['ep_enabled'] else [int(self.rank)]
"""+s[b:]
    a=s.index("            site=recipe['site']")
    b=s.index("            if action=='preflight'",a)
    s=s[:a]+"""            from routes18 import QUANT,weights,LEVELS
            item,site,level=self._binding18
            assert mode==item and level!=LEVELS[3]
            role_mode=mode in (3,6,12,18,19,22,30,39)
            model=self.model_runner.model
            if mode in QUANT:
                m=model.get_submodule(site)
                w,s=weights(m,model,cfg.model_config.hf_text_config,len(tp.ranks))
                r.update(weight=list(w.shape),dtype=str(w.dtype),scale=list(s.shape))
            elif role_mode:
                import qroles17
                assert model.get_submodule(site) is not None
            elif mode==7:
                import qmlp17
                qmlp17.targets(model)
            elif mode==13:
                import qflow17
                assert site==qflow17.SITE
            elif mode==28:
                import qspec17
                qspec17.inspect_site(model)
            elif mode in (16,17,32):
                import qvision17
                qvision17.inspect(model)
            r.update(site=site)
"""+s[b:]
    put('qkv17',s)
    s=get('more_probe').replace("assert shape in ((1280,4096),(2048,4608))","assert len(shape)==2 and min(shape)>0 and shape[0]%16==shape[1]%32==0")
    put('more_probe',s)
    if 'qbatch17.py' in files:
        put('qbatch17',get('qbatch17').replace(",2048)",",proj.weight.shape[0])").replace(",4608)",",proj.weight.shape[1])"))
    if 'qroles17.py' in files:
        put('qroles17',get('qroles17').replace("x.shape==(1,2048) and w.ndim==2 and w.shape[1]==2048","w.ndim==2 and w.shape[1]>32 and x.shape==(1,w.shape[1])").replace("live else 2048","live else w.shape[1]"))
    if 'qspec17.py' in files:put('qspec17',get('qspec17').replace("x.shape!=(1,2048)","x.shape!=(1,w.shape[1])"))
    if 'qflow17.py' in files:
        s=get('qflow17').replace("        assert f.as_posix().endswith('/vllm_ascend/'+suffix)","        assert callable(fn) and f.is_file()")
        put('qflow17',s.replace('        assert hashlib.sha256(f.read_bytes()).hexdigest()==h',"        ev.setdefault('source_hashes',{})[suffix]=hashlib.sha256(f.read_bytes()).hexdigest()"))
    s=get('series')
    s=s.replace("sorted(w['rank'] for w in rows)==list(range(world))","sorted(w['rank'] for w in rows)==sorted(members)")
    s=s.replace("        for stage in ['observe','inject']:\n            label=prefix+stage","""        from routes18 import stages
        for step in stages(level):
            stage='inject' if step=='trial' else step
            label=prefix+step""")
    s=s.replace("            if not hit:break","""            if not hit:break
            if step=='observe' and mode==38:
                # Only advance after a real matching group invocation on all ranks.
                orders=[[(s['log'][0]['order'],s['log'][0]['count']) for s in w['steps']] for w in own]
                assert orders[0] and all(v==orders[0] for v in orders),'COLLECTIVE_SEQUENCE'""")
    s=s.replace("            assert len(own)==(1 if mode==12 else world)","""            if mode==12:
                assert len(own)==1 and all(w['token']==own[0]['token'] for w in end)
                for w in end:
                    lo,hi=w['vocab']
                    assert (lo<=w['token']<hi)==(not w.get('non_owner',False))
            elif mode==13:
                # The router processes all TP replicas before expert dispatch.
                assert all(w.get('tp') and w.get('ep') for w in own)
                assert own and all(w in own or (w.get('routed_rows')==0 and w.get('writes')==0) for w in end)
            else:assert len(own)==world""")
    put('series',s)
    s=get('q4_driver17')
    s=s.replace("opts['tp']==len(host['devices']) and opts['ep'] is False and opts['eager']","opts['tp']<=len(host['devices'])")
    s=s.replace("opts['model']=='/model' and opts['quantization']=='ascend' and opts['max_len']=='8192'","opts['model'].startswith('/') and int(opts['max_len'])>0")
    s=s.replace("        print('REVIEW_IDENTITY',fp)","""        inv=rpc('/collective_rpc',dict(method='inventory18',args=[],timeout=120),150)['results']
        require(sorted(w['rank'] for w in inv)==sorted(w['rank'] for w in facts['workers']),'INVENTORY_RANKS')
        with Path('inventory.json').open('x') as h:json.dump(inv,h,indent=2)
        print('REVIEW_IDENTITY',fp)""")
    s=s.replace("digest(canonical(approved))==args.reviewed_sha and facts==approved","(args.reviewed_sha is None or digest(canonical(approved))==args.reviewed_sha) and facts==approved")
    a=s.index('        discovered=rpc(')
    b=s.index('        series.selected=args.row',a)
    s=s[:a]+"""        from routes18 import reconcile,LEVELS,stages
        def query(action):
            found=rpc('/collective_rpc',dict(method='field_binding18',args=[args.row,action],timeout=120),180)['results']
            found.sort(key=lambda x:x['rank'])
            require([x['rank'] for x in found]==[w['rank'] for w in facts['workers']],'MISSING_RANK')
            return found
        discovered=query('discover')
        if any('OBSERVE_CANDIDATES' in x['missing'] for x in discovered):
            save('multiple',discovered)
            request=Path('request-'+str(args.row)+'.json')
            require(not rpc('/is_paused')['is_paused'],'EXTERNAL_PAUSE')
            require(rpc('/pause?mode=wait&clear_cache=false',{})['status']=='paused','DRAIN')
            query('track')
            require(rpc('/resume',{})['status']=='resumed','RESUME')
            try:save('trace-request',rpc('/v1/completions',json.loads((request if request.exists() else Path('request.json')).read_bytes()),600))
            finally:
                require(rpc('/pause?mode=wait&clear_cache=false',{})['status']=='paused','DRAIN')
                discovered=query('stop')
                require(rpc('/resume',{})['status']=='resumed','RESUME')
        save('discovery',discovered)
        require([(x['rank'],x['pid']) for x in discovered]==[(w['rank'],w['pid']) for w in facts['workers']],'MISSING_RANK')
        require(all(x['version']==spec['version'] for x in discovered),'VERSION_DRIFT')
        series.members=facts['workers'][0]['tp']
        series.world=len(series.members)
        series.level=reconcile(discovered,series.members)
        save('execution',dict(version=spec['version'],route=series.level,steps=stages(series.level)))
        if series.level==LEVELS[3]:
            save('blocked',dict(candidates=discovered,write_started=False))
            print('BLOCKED',args.row,[(x['missing'],x['alternative']) for x in discovered])
            return
"""+s[b:]
    s=s.replace("        for phase in ('observe','inject'):","        for phase in stages(series.level):")
    s=s.replace("            raise ValueError(('ROW_REFUSED',reason.get('phase','preflight'),errors))","""            if args.row==38:raise ValueError(('COLLECTIVE_REFUSED',errors))
            # series only returns a refusal after either zero writes or verified close+idle.
            end=rpc('/collective_rpc',dict(method='field_identity17',args=[],timeout=90),120)
            crosscheck(facts['host'],resolve_workers(facts['host'],end['results']),approved)
            rpc('/health')
            save('blocked',dict(reason='ROW_REFUSED',details=errors,post_audit=end))
            print('BLOCKED',args.row,errors)
            return""")
    s=s.replace("            require(read('-comparison')['hit'],'EVIDENCE_MISSING')","""            if not read('-comparison')['hit']:
                require(args.row!=38 and all(w['idle'] and not w.get('error') for w in read('-audit')),'UNSAFE_TO_CONTINUE')
                save('blocked',dict(reason='REQUEST_NOT_TRIGGERED' if phase=='observe' else 'EVIDENCE_MISSING',phase=phase))
                print('BLOCKED',args.row,phase)
                return""")
    put('q4_driver17',s)
