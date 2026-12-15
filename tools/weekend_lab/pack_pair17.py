"""V4.1 field build with five paired trials. Keep original released directories immutable."""
from pack_ds17 import prepare as initial,OUT,D,ROOT,replace,pack,sha,json,zipfile,io,sys,subprocess
from dsrow_1214 import build as previous
from pathlib import Path
import inspect
from review_dswin17 import verify_rope,verify_mass,verify_destination

NEW={6:('rotary_wrap4096','dsrope-r2'),15:('detached_rotary','dsrope-r2'),22:('previous_rotary','dsrow-r1'),
     26:('private_residual_destination','dsdest-r1'),28:('first_causal_key_repeat','dsmass-r3')}

def prepare():
    first,f=initial()
    # Preserve the original 20-row archive. The full model and the four-layer
    # sample have different index sources. Bind exactly the same role at arm.
    f['index_target18.py']=(D/'index_target18.py').read_bytes()
    f['extra17.py']=replace(f['extra17.py'].decode(),"""        matches=[(n,m) for n,m in modules.items() if n.endswith('.layers.1.self_attn.indexer.wq_b')]
        require(len(matches)==1,'INDEXER_COUNT')
        target,module=matches[0]""","""        from index_target18 import index_target
        target,module=index_target(model,runner.vllm_config.model_config.hf_text_config)""").encode()
    cache=replace(f['ds_cache17.py'].decode(),"""def input20(ev,pins,model,live):
    site,=[n for n,m in model.named_modules() if n.endswith('.layers.1.self_attn.indexer.wq_b')]
    mod=model.get_submodule(site)""","""def input20(ev,pins,model,cfg,live):
    from index_target18 import index_target
    site,mod=index_target(model,cfg)""")
    f['ds_cache17.py']=replace(cache,'return input20(ev,pins,model,live)','return input20(ev,pins,model,cfg,live)').encode()
    d=json.loads(f['v41.json'])
    rows=json.loads(f['rows.json'])
    trial=json.loads(f['v41.json'])['cases'][0]
    fixtures={}
    for i,(short,rev) in NEW.items():
        w='ds41.'+short
        c=dict(trial,row=i,variant=w,adapter='paired',select='only',rule=dict(kind='paired',component=w))
        if i==6:c['request']=dict(c['request'],prompt=[30+j%170 for j in range(4098)])
        d['cases'].append(c)
        assert rows[i-1]['row']==i and rows[i-1]['variant'] is None
        rows[i-1].update(scope='A2 TP2 EP2 四层量化小样，配对验证',variant=w,
            gap='仅投影目的区，未证明 FIA 内核内部错误' if i==26 else 'A3、八卡与真实权重待验证')
        report=json.loads((OUT/f'dcat-blue-1214-v41-{rev}-review.json').read_bytes())
        rec=report['observations'][str(i)]
        fixtures[i]={}
        for phase in ('control','live'):
            fixtures[i][phase]=[{k:v for k,v in record.items() if k not in ('owner','pid','tp','ep','rank')}
                                for record in rec[phase]]
    assert len(d['cases'])==25 and len({c['row'] for c in d['cases']})==25
    f.update({'v41.json':pack(d),'rows.json':pack(rows),'test_paired.json':pack(fixtures)})
    for k in ('ds_mass17.py','ds_dest17.py','ds_rope17.py','pair_worker17.py'):f[k]=(D/k).read_bytes()
    f['ds_row17.py']=previous('v41','dsrow-r1')[1]['ds_rope17.py']
    for i,k in ((15,'ds_rope17.py'),(22,'ds_row17.py'),(26,'ds_dest17.py'),(28,'ds_mass17.py')):
        pin=json.loads((OUT/('dcat-blue-1214-v41-'+NEW[i][1]+'-input.json')).read_bytes())
        assert sha(f[k])==pin['files']['ds_rope17.py' if i==22 else k],k
    f['pair_protocol17.py']=(b'from rules17 import require\n'+(D/'pair_protocol17.py').read_bytes()+
        ('\n'+'\n'.join(inspect.getsource(x) for x in (verify_rope,verify_mass,verify_destination))).encode())
    s=f['increment_worker.py'].decode()
    s=replace(s,"        if self.kind=='extra':","""        if self.kind=='paired':
            from pair_worker17 import paired
            return paired(self,op)
        if self.kind=='extra':""")
    s=replace(s,"                if case['adapter']=='extra':","""                if case['adapter']=='paired':
                    from pair_worker17 import paired_target
                    target=paired_target(runner,case)
                    if op=='arm':require(d.get('stage') in ('observe','inject'),'STAGE')
                elif case['adapter']=='extra':""")
    s=replace(s,"                    trial.run('inject')","""                    trial.live=d.get('stage')=='inject'
                    trial.run('inject')""")
    f['increment_worker.py']=s.encode()
    s=replace(f['run17.py'].decode(),"def rpc(op):","def rpc(op,pre='',stage=None):")
    s=replace(s,"save(prefix+op,reply)","save(prefix+pre+op,reply)")
    s=replace(s,"session=session,row=case['row']","session=session,stage=stage,row=case['row']")
    s=replace(s,"['prompt_tokens']==64","['prompt_tokens']==(4098 if case['row']==6 else 64)")
    s=replace(s,"        before=request('base')","""        if case['adapter']=='paired' and not discovery:
            from pair_protocol17 import paired_run
            paired_run(rpc,request,paused,resume,save,call,case,world,session,pin,model)
            print(model,case['row'],case['variant'],targets[0],flush=True)
            continue
        before=request('base')""")
    f['run17.py']=s.encode()
    s=replace(f['test_increment.py'].decode(),"prompt_tokens=64","prompt_tokens=len(data['prompt'])")
    s=replace(s,"        conn.send(out)","""            if c['adapter']=='paired':
                import json
                pair=json.loads(Path(__file__).with_name('test_paired.json').read_bytes())[str(c['row'])]
                out['counts']=dict(pair['control' if d['stage']=='observe' else 'live'][i%2],
                                   site=site['site'],owner=d['session'])
                if error=='consumer' and i==4:out['counts']['reads']=0
        conn.send(out)""")
    s=replace(s,"    def test_rule(self):","""    def test_missing_consumer(self):
        with self.assertRaises(RuntimeError):self.exercise('v41','consumer')
    def test_rule(self):""")
    f['test_increment.py']=s.encode()
    f['README.md']=("""# V4.1 双阶段增量验证

第 20、37 行由 index_source_layer_ids 确定第一个实际投影，小样第 1 层、40 层模型第 2 层。选点不唯一或几何不一致即拒绝。
本包的 v41.json 共 25 行，包含下文的 20 行和新增的 6、15、22、26、28。逐行执行方式相同。
第 6 行使用 4098 个提示 token，核对 4095 保持、4096 与 4097 回绕。第 22 行在 64 个提示 token 上只替换最后一行。
第 15 行验证独立副本使联合 KV 的原别名丢失更新，第 26 行仅验证投影输出重定向到私有残差，第 28 行校验真实 sink 和首个因果键。
这五项先做零写入对照并清理，再注入并再次清理。保留 control 和正式观测的两组凭据。
test_paired.json 仅供八进程 CPU 回放测试。实机执行不读取该文件。蓝区不在此包中提供真实权重验证或产品准入。

""".encode()+f['README.md'])
    for k,v in f.items():
        if k.endswith('.py'):compile(v,k,'exec')
    f['SHA256SUMS']=''.join(sha(f[k])+'  '+k+'\n' for k in sorted(f) if k!='SHA256SUMS').encode()
    return first,f

def build():
    pieces=prepare()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for folder,part in zip(('increment','yellow-kit'),reversed(pieces)):
            for k in sorted(part):z.writestr(zipfile.ZipInfo(folder+'/'+k),part[k],compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()

if __name__=='__main__':
    data=build()
    dst=ROOT/'.codex-tmp'/('v41-pair-dev-'+sha(data)[:12])
    with zipfile.ZipFile(io.BytesIO(data)) as z:z.extractall(dst)
    print(dst.name,sha(data),flush=True)
    dst.with_suffix('.zip').write_bytes(data)
    subprocess.run([sys.executable,'-B',str(dst/'increment/test_increment.py')],check=True,stdout=subprocess.DEVNULL)
