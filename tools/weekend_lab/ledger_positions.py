"""Rebuild the development ledger from closed, verified windows. Never register."""
import sys,json,collections
from v4_1214 import BASE,D,ROOT,OUT,sha,pack
from trialset_1214 import plan
from positions_v4p1 import match
sys.path.insert(0,str(ROOT))
from dcatpfi_tools.records import CapabilityRecords,digest

def read(p,k):return json.loads((p/(k+'.json')).read_bytes())

def check(p):
    manifest=read(p,'SHA256SUMS')
    for f,h in manifest.items():assert sha((p/f).read_bytes())==h,f
    inputs=read(OUT,p.name+'-input')
    for f,h in inputs['files'].items():assert manifest[f]==h
    assert read(p,'state')['closed']
    return inputs,manifest

def write(model,windows,ledger):
    recipes,decisions,source=plan(model,'discovery-r2')
    trial=BASE/f'dcat-blue-1214-{model}-{windows[-1]}'
    inputs,files=check(trial)
    census=read(source,'census14-end')
    discovery=sha((source/'SHA256SUMS.json').read_bytes())
    identity=dict(image_sha256=inputs['image'].split(':')[1],package_content={
        k:v for k,v in files.items() if k.endswith('.whl')},
        model_config_sha256=files['config.json'],quantization_sha256=files['quant_model_description.json'],
        adapter_sha256=digest({f:files[f] for f in ('discover_worker.py','position_worker.py','positions_v4p1.py','match_positions.py','recipes.json','address_ranges.py') if f in files}),
        launch=dict(tp=len(census[0]['geometry']['tp']),ep=len(census[0]['geometry']['ep']),arguments=read(trial,'launch')[read(trial,'launch').index('--tensor-parallel-size'):],
                    service=files['service.sh']))
    db=CapabilityRecords(ledger,model,identity)
    for n,row in decisions.items():
        cost='确实不适用' if row['role'].startswith('vision.') else '需新增适配' if row['category']=='必须新增' else row['category']
        db.recognize(n,cost=cost,conditions=row['sites'][0]['checks'],sites=row['sites'],reason=row['reason'],source=discovery)
    for label in windows:
        p=BASE/f'dcat-blue-1214-{model}-{label}'
        inp,manifest=check(p)
        if not (p/'decisions.json').exists():continue
        assert inp['image']==inputs['image']
        assert all(manifest[k]==v for k,v in files.items() if k in inputs['files'] and
                   k not in ('launch.json','input.json','subset.json','run_window.py')),label
        facts=read(p,'census14-end')
        assert read(p,'decisions')==read(p,'frozen')==decisions==match(recipes,facts,len(census[0]['geometry']['tp']))
        assert {r['rank']:r['geometry'] for r in facts}=={r['rank']:r['geometry'] for r in census}
        for n,row in decisions.items():
            if not (p/(n+'-arm.json')).exists():continue
            assert row['candidate']
            armed={r['rank']:r for r in read(p,n+'-arm')}
            outcome=read(p,n+'-outcome') if (p/(n+'-outcome.json')).exists() else {}
            closed=read(p,n+'-close') if (p/(n+'-close.json')).exists() else []
            workers=[]
            for c in closed:
                i=c['rank']
                w=next(z for z in facts if z['rank']==i)
                assert w['pid']==armed[i]['pid']==c['pid']
                error=c.get('error') or armed[i].get('error') or str(outcome.get('error') or '') or ''
                valid=bool(outcome and not error and outcome['fault'] and outcome['baseline']==outcome['after'])
                ok=bool(c.get('writes') and c.get('reads')==c['writes'] and c['changed']>0 and c['failed']==0)
                if not ok and not error and not c.get('non_owner'):error='未证明发生变化且每次均被消费'
                workers.append(dict(c,opened='error' not in armed[i],read=ok,restored=bool(c.get('restored') and outcome and outcome['baseline']==outcome['after']),
                    vocab_start=w['geometry']['vocab'][0],reason=error,
                    token_changed=bool(valid and outcome['baseline']!=outcome['fault']),failed=c.get('failed',0) if valid else 1))
            db.validate(n,workers,evidence=sha((p/'SHA256SUMS.json').read_bytes()),origin='BLUE')
    assert read(trial,'state')['phase']=='FINISHED'
    assert read(trial,'after-challenges')['choices']==read(trial,'base')['choices']
    challenged={}
    for n in read(trial,'challenge'):
        arm=read(trial,n+'-challenge-arm')
        close=read(trial,n+'-challenge-close')
        for response in (arm,close):
            if b'export DCAT_IMAGE_DIGEST=' in (trial/'service.sh').read_bytes():
                assert all(x['image']==inputs['image'] for x in response)
            assert len(response)==len(facts) and {(w['rank'],w['pid']) for w in response}=={(w['rank'],w['pid']) for w in facts}
        for w in close:
            assert not any(w['audit'][k] for k in ('owner','active_hooks','snapshots','kv_leases','method_pins','pending','recovery_required','native_regions','hccl_state'))
        assert all(w.get('opened') is False and w.get('reason') for w in arm),'REVIEW_POSSIBLE_FALSE_NEGATIVE:'+n
        challenged[n]=' / '.join(sorted(set(w['reason'].removeprefix('ValueError:') for w in arm)))
    assert set(challenged)=={n for n,d in decisions.items() if not d['candidate']}
    rows=db.rows()
    assert set(rows)==set(decisions)
    dimensions={k:collections.Counter(r[k] for r in rows.values()) for k in ('cost','verification','entry')}
    status=collections.Counter()
    categories=collections.Counter()
    by_component=collections.Counter()
    lines=['# '+model+' · TP2 / EP2 · dummy 小样','',
           '逐项核对两个 rank。写入/读取按 rank 列出。第 12 行非词表归属 rank 应为 0/0。关闭项列出实机拒绝点。dummy 不评价推理效果。','',
           '| 机制 | 角色 | 预测 | 适配成本 | 验证程度 | 入口 | 写入/读取或拒绝点 | 恢复 |',
           '|---|---|---|---|---|---|---|---|']
    for n,r in sorted(rows.items()):
        d=decisions[n]
        a=r['attempts'][-1] if r['attempts'] else {}
        ws=a.get('workers',[])
        state='通过' if a.get('passed') else '待补证' if a else '未测' if d['candidate'] else '不适用' if d['role'].startswith('vision.') else '缺适配'
        status[state]+=1
        categories[d['category']]+=1
        if d['component']:by_component[d['component']]+=1
        counts=' · '.join(str(w['rank'])+'='+str(w.get('writes',0))+'/'+str(w.get('reads',0)) for w in ws)
        if not ws:counts=challenged.get(n,'—')
        restored=('是' if len(ws)==len(census) and all(w['restored'] for w in ws) else '未证实') if a else '—'
        lines.append('| '+' | '.join([n,d['role'],d['state'],r['cost'],r['verification'],r['entry'],counts,restored])+' |')
    lines.extend(['','## 分层抽查','',f'覆盖 {len(challenged)} 项，{len(set(decisions[n]["role"] for n in challenged))} 个角色。全部在写入前拒绝，两 rank 清理审计通过，末次推理与基线一致。没有证实误拒，未能绕过部署前置条件独立评价的项不计误拒率。',''])
    for k,c in dimensions.items():lines.append('- '+k+' '+'，'.join(f'{n} {v}' for n,v in c.items()))
    lines.extend(['','## 现场关闭原因','']+[f'- {k} {v}' for k,v in collections.Counter(challenged.values()).items()])
    (OUT/(model+'-positions.md')).write_bytes(('\n'.join(lines)+'\n').encode())
    summary=dict(dimensions=dimensions,challenge=challenged,manifest=sha((trial/'SHA256SUMS.json').read_bytes()),
                 confirmed_false_negatives=0,false_negative_rate=None,deployment=db.key,source=discovery,counts=status,classification=categories,dependencies=by_component.most_common(),
                 states=collections.Counter(d['state'] for d in decisions.values()),qualification_granted=False)
    (OUT/(model+'-positions.json')).write_bytes(pack(summary))
    print(model,status,categories)
if __name__=='__main__':
    write(sys.argv[1],sys.argv[2:],OUT/'capability-records.json')
