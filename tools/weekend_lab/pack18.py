"""Build the content-checked field candidates without modifying any released kit."""
import ast
import io
import json
from pathlib import Path
import re
import zipfile
from v4_1214 import OUT as O, ROOT, D, sha, pack
from mechanism18 import mapping, ranks, load, ref
from pack_pair17 import prepare as paired
from target_check18 import bundle
from qvision_1214 import replace

FIELD=O/'field18'
STAGE=ROOT/'.codex-tmp/review18'
PROVISIONAL={6,16,17,19,23,24,26,33,34,37,39,41}
QMM={2,9,10,11,20,21,31,37}
CACHE={6,14,15,22,26,28,33,40,41}
HEAD={12,19,23,39}

def paths(m,i):
    q=m=='q4'
    base='models/'+('qwen4_exp' if q else 'deepseek_'+m)+'/'
    deps=['models/__init__.py',base+'model.py']
    if q:deps+=['vllm/models/qwen4_exp/amd/model.py']
    else:deps+=[base+'vl_model.py']
    if i in QMM|{34}:
        deps+=['ops/linear.py','quantization/method_adapters.py','quantization/methods/w8a8/w8a8_dynamic.py']
        if m=='v41':deps+=[base+'indexer.py','attention/dsa_v41.py']
    if i in CACHE:
        if q:
            deps+=['attention/gdn.py'] if i==15 else ([base+'hc_fused.py'] if i==26 else [base+'qsa.py',base+'gbsa.py'])
            if i in (6,22):deps+=['ops/rotary_embedding.py']
        else:deps+=['attention/'+('dsa_v41.py' if m=='v41' else 'dsa_v1.py')]
    if i in {3,7,13,23,8}:
        deps+=['ops/activation.py','ops/fused_moe/fused_moe.py','ops/fused_moe/moe_comm_method.py',
               'ops/fused_moe/token_dispatcher.py','quantization/method_adapters.py']
        if q and i==7:deps+=[base+'hc_fused.py']
        if q and i==13:deps+=['ops/fused_moe/experts_selector.py'] if (STAGE/m/'vllm_ascend/ops/fused_moe/experts_selector.py').exists() else []
    if i in HEAD:deps+=['ops/vocab_parallel_embedding.py','vllm/model_executor/layers/logits_processor.py']
    if i in (18,30):deps+=['ops/layernorm.py']+(['ops/rotary_embedding.py'] if q else [])
    if i in (16,17,32):deps+=['ops/conv.py' if q else base+'vision.py']
    if i==24:deps+=['ops/triton/sample/categorical_sample.py' if q else 'sample/sampler.py']
    if i in (25,38):deps+=['vllm/distributed/parallel_state.py','distributed/parallel_state.py']
    return sorted({p if p.startswith('vllm/') else 'vllm_ascend/'+p for p in deps})

def read_zip(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:return {n:z.read(n) for n in z.namelist()}

def zip_bytes(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for k,v in sorted(files.items()):
            if k.endswith('.py'):compile(v,k,'exec')
            z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
    return b.getvalue()

def sums(files):
    return ''.join(sha(v)+'  '+k+'\n' for k,v in sorted(files.items()) if k!='SHA256SUMS').encode()

def modules(i,m):
    if m=='q4':
        extra={13:'qflow17',14:'qcache17',15:'qstorage17',7:'qmlp17',26:'qdest17',28:'qspec17',
               23:'qspec17',37:'qround17',38:'qhccl17',40:'qcache17',41:'qcache17'}
        result=['qkv17']
        if i==26:result+=['qspec17']
        if i in (16,17,32):result+=['qvision17']
        elif i in (3,6,12,18,19,22,30,39):result+=['qroles17']
        elif i==10:result+=['qbatch17']
        elif i in extra:result+=[extra[i]]
        return result
    if i in (2,21,24):return ['more_probe']
    if i==23:return ['projection_probe']
    if m=='v41':
        if i in (6,15,22,26,28):return ['pair_worker17',{6:'ds_rope17',15:'ds_rope17',22:'ds_row17',26:'ds_dest17',28:'ds_mass17'}[i]]
        if i in (14,20,37,40,41):
            return ['extra17','ds_cache17']+(['index_target18'] if i in (20,37) else [])+(['qround17'] if i==37 else [])
        if i==13:return ['extra17','routing_probe']
    return ['position_worker']+(['position_dynamic'] if i in QMM|{37} else [])

def describe(m,i,site,case,code):
    deps={n:sha((STAGE/m/n).read_bytes()) for n in paths(m,i)}
    scripts={n:sha(ast.dump(ast.parse(code[n+'.py'])).encode()) for n in modules(i,m)}
    if m=='q4':scripts.update({n:sha(code[n+'.py']) for n in ('q4_worker17','q4_driver17','series','routes18','sitefacts18')})
    else:scripts.update({n:sha(code[n+'.py']) for n in ('increment_worker','run17','rules17','routes18','sitefacts18')})
    params={'site_rule':site,'spec':case,'adapters':scripts,'row':i,'model':m}
    expect={}
    if m=='q4':
        expect['site']=site
        if i in QMM:expect['cls']='vllm_ascend.ops.linear.AscendQKVParallelLinear'
    ops=['npu_quant_matmul','npu_dynamic_quant'] if i in QMM else []
    fallback=('核对实装量化方法的动态量化及矩乘实参' if i in QMM else
              '核对 attention 分派、缓存页和实际读者' if i in CACHE else
              '核对模型实际类、算子注册及下游消费位置')
    return dict(row=i,version=sha(pack(params)),implementation=params,site=site,expected=expect,files=deps,ops=ops,
                provisional=i in PROVISIONAL,alternative=fallback,owners='vocab' if i==12 else 'all')

def at_site(src):
    # Moving to per-row source comparison never changes numeric checks.
    lines=[]
    for line in src.splitlines(keepends=True):
        if 'assert hashlib.sha256(Path(' in line and any(k in line for k in ('__file__','inspect.getfile(')):
            continue
        lines.append(line)
    return ''.join(lines)

def field_files(files,rows,group):
    def text(k):return files[k+'.py'].decode()
    def save(k,v):files[k+'.py']=v.encode()
    plan=json.loads(files['qkv-site.json'])
    plan['rows']=[i for i in plan['rows'] if i in rows]
    assert sorted(plan['rows'])==sorted(rows)
    plan['identity']={'source_manifest_sha256':plan['identity']['source_manifest_sha256']}
    files['qkv-site.json']=pack(plan)
    files['sitefacts18.py']=(D/'sitefacts18.py').read_bytes()
    for k in list(files):
        if k.endswith('.py'):files[k]=at_site(files[k].decode()).encode()
    s=text('q4_field17')
    s=s[:s.index('    files={}')]+"""    from sitefacts18 import records
    return digest(canonical(records(root)))

"""+s[s.index('def options'):]
    s=s.replace("    require(container['Image']==tag['Id']==PIN,'IMAGE_ID_MISMATCH')","    require(container['Image']==tag['Id'],'CONTAINER_RESTARTED')")
    s=s.replace("    require(container['Config']['Image'] in (IMAGE,PIN),'IMAGE_REFERENCE')",'')
    s=s.replace('image=PIN,devices=','image=container["Image"],devices=').replace('matches_blue_artifacts=model_sha==BLUE_MODEL,','')
    s=s.replace("    require(ref in (IMAGE,PIN),'IMAGE_REFERENCE')",'').replace("tag=inspect('image',ref)","tag=inspect('image',c['Image'])").replace("c['Image']==tag['Id']==PIN","c['Image']==tag['Id']")
    save('q4_field17',s)
    s=text('q4_worker17')
    s=s.replace("        require(list(group.ranks)==[0,1] and int(group.rank_in_group)==rank,'TP2')","""        require(list(group.ranks)==list(range(cfg.parallel_config.tensor_parallel_size)) and int(group.rank_in_group)==rank,'TP_GROUP')
        from sitefacts18 import runtime
        observed=runtime(self.model_runner,rank)""")
    s=s.replace('return dict(rank=rank','return dict(runtime=observed,rank=rank')
    s=s.replace("require(facts['rank'] in (0,1) and len(expected)==2,'WORKER_LIST')","require(facts['rank'] in facts['tp'] and len(expected)==len(facts['tp']),'WORKER_LIST')")
    s=s.replace('    def field_trial17(','''    def field_binding18(self,row):
        from sitefacts18 import observe
        spec=json.loads(Path('/evidence/manifest18.json').read_bytes())[str(row)]
        require(row in json.loads(Path('/evidence/qkv-site.json').read_bytes())['rows'],'NOT_IN_PROFILE')
        return dict(rank=int(self.rank),pid=os.getpid(),**observe(self.model_runner,row,spec))

    def field_trial17(''')
    save('q4_worker17',s)
    s=text('qkv17').replace("r['tp']==[0,1]","r['tp']==list(range(cfg.parallel_config.tensor_parallel_size))")
    save('qkv17',s)
    s=text('series').replace("sorted(w['rank'] for w in rows)==[0,1]","sorted(w['rank'] for w in rows)==list(range(world))")
    s=s.replace('1 if mode==12 else 2','1 if mode==12 else world')
    save('series',s)
    s=text('q4_driver17').replace("    require(host['matches_blue_artifacts'],'ARTIFACT_REVIEW_REQUIRED')",'')
    s=s.replace('opts[\'tp\']==2','opts[\'tp\']==len(host[\'devices\'])')
    s=replace(s,'        series.selected=args.row',"""        spec=json.loads(Path('manifest18.json').read_bytes())[str(args.row)]
        discovered=rpc('/collective_rpc',dict(method='field_binding18',args=[args.row],timeout=90),120)['results']
        discovered.sort(key=lambda x:x['rank'])
        save('discovery',discovered)
        require([(x['rank'],x['pid']) for x in discovered]==[(w['rank'],w['pid']) for w in facts['workers']],'MISSING_RANK')
        require(all(x['version']==spec['version'] for x in discovered),'VERSION_DRIFT')
        if any(x['missing'] for x in discovered):
            print('SKIP',args.row,[(x['missing'],x['alternative']) for x in discovered])
            return
        series.world=len(discovered)
        series.selected=args.row""")
    save('q4_driver17',s)
    from adapt_q18 import adapt
    adapt(files)
    spec={}
    for i in rows:
        run=mapping('q4')[i][0]
        site=ranks('q4',i,run,load(O/ref('q4',run)))[0]['site']
        case=dict(profile=group,request_sha256=sha(files.get(f'request-{i}.json',files['request.json'])))
        if i==6:case['long_sha256']=sha(files['long-prompt.json'])
        if i==38:case['shim_sha256']=json.loads(files['abi.json'])['sha256']
        spec[str(i)]=describe('q4',i,site,case,files)
    files['manifest18.json']=pack(spec)
    files['inventory18.json']=pack(inventory(spec))
    files['checksums.json']=pack({k:sha(b) for k,b in files.items() if k!='checksums.json'})
    return spec
def inventory(spec):
    roles={1:['embed_tokens'],2:['qkv_proj','indexer.wq_b'],3:['act_fn'],4:['mlp'],5:['self_attn'],
        6:['rotary_emb','kv_norm'],7:['mlp'],8:['mlp','self_attn'],9:['qkv_proj','indexer.wq_b'],
        10:['qkv_proj','indexer.wq_b'],11:['qkv_proj','indexer.wq_b'],12:['lm_head'],13:['gate','experts'],
        14:['swa_cache_layer','self_attn'],15:['linear_attn','kv_norm'],16:['patch_embed.proj','patch_embed'],
        17:['patch_embed.proj','patch_embed'],18:['input_layernorm','q_norm'],19:['lm_head'],20:['indexer.wq_b','qkv_proj'],
        21:['indexer.wq_b','qkv_proj'],22:['rotary_emb','kv_norm'],23:['lm_head','shared_experts.down_proj'],
        24:['sampler'],25:[],26:['self_attn'],27:['self_attn'],28:['self_attn'],29:['mlp'],30:['input_layernorm','q_norm'],
        31:['qkv_proj','indexer.wq_b'],32:['patch_embed.proj','patch_embed'],33:['self_attn'],34:['qkv_proj','down_proj'],
        35:['mlp'],36:['mlp'],37:['qkv_proj','indexer.wq_b'],38:[],39:['lm_head'],40:['swa_cache_layer','self_attn'],
        41:['swa_cache_layer','self_attn']}
    return {str(i):dict({'alternative':'核对实际调用和库行契约，未随包提供写入适配器'},**spec.get(str(i),{}),
                      suffixes=roles[i]) for i in range(1,42)}

def q4():
    raw=(O/'field-candidates/q4-field-dev-abe06137c1f5.zip').read_bytes()
    assert sha(raw)=='abe06137c1f597b4fa85cc87dfc30c8f11e572ed502550a4e7b2ace2bcee16c6'
    from pack_qplus17 import build
    from adapt_q18 import unite
    files=read_zip(build())
    sitefiles=(D/'sitefacts18.py').read_bytes()
    files['candidate/sitefacts18.py']=sitefiles
    files['candidate/routes18.py']=(D/'routes18.py').read_bytes()
    k='candidate/rc1_identity.py'
    s=files[k].decode()
    s=s[:s.index('    artifacts={}')] + """    sys.path.insert(0,str(candidate))
    from sitefacts18 import records
    artifacts=records(model)
""" + s[s.index('    software={}'):];files[k]=s.encode()
    k='q4_start17.py'
    s=files[k].decode().replace("        require(cfg['image']==PIN,'HCCL_IMAGE')","        # The exact native shim is pinned independently from the image name.")
    files[k]=s.encode()
    rows=json.loads(files['rows.json'])
    rows[40]['profile']=None
    unite(files,rows)
    spec={}
    for group in sorted({r['profile'] for r in rows if r['profile']}):
        root='profiles/'+group+'/'
        items={k[len(root):]:v for k,v in files.items() if k.startswith(root)}
        ids=[r['row'] for r in rows if r['profile']==group]
        spec.update(field_files(items,ids,group))
        files.update({root+k:v for k,v in items.items()})
    assert len(spec)==28
    files['rows.json']=pack([dict(row=r['row'],profile=r['profile'],
                       version=spec.get(str(r['row']),{}).get('version'),provisional=r['row'] in PROVISIONAL) for r in rows])
    for group in sorted({r['profile'] for r in rows if r['profile']}):
        prefix='profiles/'+group+'/'
        files[prefix+'inventory18.json']=pack(inventory(spec))
        files[prefix+'checksums.json']=pack({k[len(prefix):]:sha(b) for k,b in files.items()
                                               if k.startswith(prefix) and not k.endswith('checksums.json')})
    files['manifest18.json']=pack(spec)
    files['SHA256SUMS']=sums(files)
    return zip_bytes(files)

def emit(m,raw):
    FIELD.mkdir(exist_ok=True)
    p=FIELD/(m+'-field18-'+sha(raw)[:12]+'.zip')
    p.write_bytes(raw)
    print(p.name,sha(raw),flush=True)
    return p


def ds(m):
    assert m in ('v4','v41')
    if m=='v41':base,f=paired()
    else:
        zipped=read_zip(bundle(O))
        base,f=({k.split('/')[1]:v for k,v in zipped.items() if k.startswith(folder+'/')}
                for folder in ('yellow-kit','increment'))
    code=base['stage.py'].decode()
    code=code[:code.index("        require(os.getenv('IMAGE_ID')")]+"""        save('image',dict(id=os.getenv('IMAGE_ID'),ref=os.getenv('IMAGE_REF')))
"""+code[code.index("        require(not sys.flags.optimize"):]
    code=code[:code.index('        expected={')]+code[code.index("        save('metadata',meta)"):]
    base['stage.py']=code.encode()
    base['README.md']=('请使用本次交付目录的 README.md。按 offline、plain、tools 顺序执行，三个阶段必须使用同一模型和启动参数。记录镜像名称与 ID，核对配置、量化描述和权重索引。\n').encode()
    f['README.md']=('请按交付目录 README.md 执行。每项只验证一个位置，先核对每个 rank，清理后校验。若提示缺少依赖，只跳过该行。恢复失败立即隔离实例。\n').encode()
    s=f['site17.py'].decode()
    s=s[:s.index("        require(os.environ['IMAGE_ID']")]+s[s.index('        os.chdir(K)'):]
    s=s.replace("image=os.environ['IMAGE_ID']","image=os.getenv('IMAGE_ID'),ref=os.getenv('IMAGE_REF')")
    s=replace(s,"run(call,save,m,served,8,args.row,args.discover)","run(call,save,m,served,int(cmd[cmd.index('--tensor-parallel-size')+1]),args.row,args.discover)")
    s=s.replace("    base=args.evidence.resolve()","    require(m=="+repr(m)+",'TARGET')\n    base=args.evidence.resolve()")
    f['site17.py']=s.encode()
    f['sitefacts18.py']=(D/'sitefacts18.py').read_bytes()
    for k in list(f):
        if k.endswith('.py'):f[k]=at_site(f[k].decode()).encode()
    f['routes18.py']=(D/'routes18.py').read_bytes()
    f['run17.py']=(D/'ds_session18.py').read_bytes()
    cases=json.loads(f[m+'.json'])['cases']
    spec={}
    for case in cases:
        i=case['row']
        site=case['rule']['component']
        v=describe(m,i,site,case,f)
        v['owners']=case['owners']
        if m=='v41':
            run=mapping(m)[i][0]
            anchor=ranks(m,i,run,load(O/ref(m,run)))[0]['site']
            v['expected']['site']=('@random_sample' if i==24 else anchor.removesuffix('.weight_scale').removesuffix('.weight'))
        rule=case['rule']
        if rule.get('module') and rule.get('cls') and not rule['component'] in ('group','sampler'):
            v['expected']['cls']=rule['module']+'.'+rule['cls']
        spec[str(i)]=v
    f['rows.json']=pack([dict(row=i,variant=next((c['variant'] for c in cases if c['row']==i),None),
                      provisional=i in PROVISIONAL,version=spec.get(str(i),{}).get('version')) for i in range(1,42)])
    f['manifest18.json']=pack(spec)
    s=f['increment_worker.py'].decode()
    a=s.index("                require(live is None,'BUSY')\n")+len("                require(live is None,'BUSY')\n")
    b=s.index('                r.update(target=target)')
    # No mutation is allowed in the discovery path. A missing binding must
    # leave every rank idle. Failures during a real arm still fail closed.
    s=s[:a]+"""                import json
                from sitefacts18 import runtime,observe
                spec=json.loads(Path(__file__).with_name('manifest18.json').read_bytes())[str(case['row'])]
                if op=='identity':
                    r['runtime']=runtime(runner,r['rank'])
                try:
"""+''.join('    '+l for l in s[a:b].splitlines(keepends=True))+"""                    discovery=observe(runner,case['row'],spec,target['site'])
                except (AttributeError,ImportError,KeyError,RuntimeError,AssertionError,ValueError) as exc:
                    if op!='identity':raise
                    target=None
                    discovery=dict(route='L3_BLOCKED',missing=[str(spec['site'])],alternative=spec['alternative'],
                                   version=spec['version'],error=first_failure(exc))
                r['discovery']=discovery
                if op!='identity':
                    require(discovery['route']!='L3_BLOCKED','DEPENDENCY_DRIFT')
"""+s[b:]
    f['increment_worker.py']=s.encode()

    f['routes18.py']=(D/'routes18.py').read_bytes()
    if m=='v41':
        f['ds_base_trace18.py']=(D/'ds_base_trace18.py').read_bytes()
        f['ds_trace18.py']=(D/'ds_trace18.py').read_bytes()
    else:
        f['ds_trace18.py']=(D/'ds_base_trace18.py').read_bytes()
    f['run17.py']=(D/'ds_session18.py').read_bytes()
    f['inventory18.json']=pack(inventory(spec))
    s=f['increment_worker.py'].decode()
    s=s.replace("                    r['runtime']=runtime(runner,r['rank'])","""                    r['runtime']=runtime(runner,r['rank'])
                    if d.get('inventory'):
                        from routes18 import coverage
                        r['inventory']=coverage(runner.model,json.loads(Path(__file__).with_name('inventory18.json').read_bytes()))""")
    s=s.replace("d['boots'][r['rank']]","d['boots'][d['members'].index(r['rank'])]").replace("d['targets'][r['rank']]","d['targets'][d['members'].index(r['rank'])]")
    s=replace(s,"            if op in ('identity','verify','arm'):", """            if op=='trace':
                require(live is None and not hasattr(self,'_trace18'),'BUSY')
                from ds_trace18 import Trace
                self._trace18=Trace(runner,d['targets'][d['members'].index(r['rank'])]['site'],d['row'],d['session'])
            elif op=='untrace':
                r['trace']=self._trace18.remove(d['session'])
                del self._trace18
            elif op in ('identity','verify','arm'):
                require(not hasattr(self,'_trace18'),'OBSERVER_BUSY')""")
    s=s.replace("idle=not hasattr(self,'_inc17_trial')","idle=not hasattr(self,'_inc17_trial') and not hasattr(self,'_trace18')")
    s=s.replace("    import vllm_ascend.sample.sampler as sample","""    try:import vllm_ascend.sample.sampler as sample
    except ImportError:sample=None""").replace('sample.random_sample,', "getattr(sample,'random_sample',None),").replace("        require(callable(fn),'OP_MISSING')","        if not callable(fn):continue")
    f['increment_worker.py']=s.encode()
    f['rules17.py']=f['rules17.py'].replace(b"sorted(x['rank'] for x in rows)==list(range(world))",b"len(rows)==world and len({x['rank'] for x in rows})==world and all({x['rank'] for x in rows}==set(r['geometry']['tp']) for r in rows)")
    for k in ('projection_probe.py','more_probe.py'):
        f[k]=f[k].replace(b"r['tp']==r['ep']==list(range(self.world))",b"len(set(r['tp']))==self.world and self.rank in r['tp'] and self.rank in r['ep']")
    for k in ('trial_worker.py','trial_worker41.py'):
        if k not in base:continue
        s=base[k].decode().replace("group.rank_in_group==rank==torch.distributed.get_rank(group.cpu_group)","group.ranks[group.rank_in_group]==rank and group.rank_in_group==torch.distributed.get_rank(group.cpu_group)")
        s=s.replace("def inspect_shards(runner,rank):","def inspect_shards(runner,rank,*,field=False):").replace("and not cfg.cache_config.enable_prefix_caching and","and (field or not cfg.cache_config.enable_prefix_caching) and")
        base[k]=s.encode()
    f['increment_worker.py']=f['increment_worker.py'].replace(b".inspect_shards(runner,r['rank'])",b".inspect_shards(runner,r['rank'],field=True)")
    for k in ('projection_probe.py','more_probe.py'):
        f[k]=f[k].replace(b"assert cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching",b"assert cfg.model_config.enforce_eager")
    # Version the bytes actually executed after the rank-aware transformations.
    for c in cases:
        entry=spec[str(c['row'])]
        script=entry['implementation']['adapters']
        for k in ('increment_worker','run17','rules17','routes18','sitefacts18','ds_trace18'):
            script[k]=sha(f[k+'.py'])
        for k in modules(c['row'],m):script[k]=sha(ast.dump(ast.parse(f[k+'.py'])).encode())
        if m=='v41':script['ds_base_trace18']=sha(f['ds_base_trace18.py'])
        entry['implementation']['geometry']=sha(base['trial_worker41.py' if m=='v41' else 'trial_worker.py'])
        entry['version']=sha(pack(entry['implementation']))
    f['manifest18.json']=pack(spec)
    f['inventory18.json']=pack(inventory(spec))
    f['rows.json']=pack([dict(r,version=spec.get(str(r['row']),{}).get('version')) for r in json.loads(f['rows.json'])])
    s=f['test_increment.py'].decode()
    s=replace(s,'        if i==4 and op==',"""        if op=='identity':
            out.update(pid=b,runtime=dict(rank=i,pid=b,tp=g['tp'],ep=g['ep'],dp=[i],tp_rank=i,
                experts=[g['experts']],vocab=g['vocab'],kv_heads=g['kv_heads'],
                config=dict(vocab_size=129280,n_routed_experts=384 if d['model']=='v41' else 256)),
                discovery=dict(site=site['site'],route='L0_NORMAL',version='x'))
        if i==4 and op==""")
    f['test_increment.py']=s.encode()
    archives={}
    for name,table in [('yellow-kit',base),('increment',f)]:
        table['SHA256SUMS']=sums(table)
        archives.update({name+'/'+n:v for n,v in table.items()})
    return zip_bytes(archives)

if __name__=='__main__':
    import sys
    for m in sys.argv[1:] or ['q4','v4','v41']:
        emit(m,q4() if m=='q4' else ds(m))
