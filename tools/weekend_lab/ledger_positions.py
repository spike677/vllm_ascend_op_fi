"""Rebuild the development ledger from closed, verified windows. Never register."""
import sys,json,collections
from v4_1214 import BASE,D,ROOT,OUT,sha,pack
from trialset_1214 import plan
from match_positions import match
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
        adapter_sha256=digest({f:files[f] for f in ('discover_worker.py','position_worker.py','match_positions.py','recipes.json')}),
        launch=dict(tp=2,ep=2,arguments=read(trial,'launch')[read(trial,'launch').index('--tensor-parallel-size'):],
                    service=files['service.sh']))
    db=CapabilityRecords(ledger,model,identity)
    for n,row in decisions.items():
        db.recognize(n,conditions=row['sites'][0]['checks'],sites=row['sites'],reason=row['reason'],source=discovery)
    for label in windows:
        p=BASE/f'dcat-blue-1214-{model}-{label}'
        inp,manifest=check(p)
        if not (p/'decisions.json').exists():continue
        assert inp['image']==inputs['image']
        assert all(manifest[k]==v for k,v in files.items() if k in inputs['files'] and
                   k not in ('launch.json','input.json','subset.json','run_window.py')),label
        facts=read(p,'census14-end')
        assert read(p,'decisions')==read(p,'frozen')==decisions==match(recipes,facts,2)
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
                    effect=bool(valid and outcome['baseline']!=outcome['fault']),failed=c.get('failed',0) if valid else 1))
            db.validate(n,workers,evidence=sha((p/'SHA256SUMS.json').read_bytes()),origin='BLUE')
    rows=db.rows()
    status=collections.Counter()
    categories=collections.Counter()
    by_component=collections.Counter()
    lines=['# '+model+' · TP2 / EP2 · dummy 小样','',
           '逐项选择一个位置，在运行时跨两个 rank 核对。效果列比较四个生成 token。没有真实权重或 A3 资格。','',
           '| 机制 | 发现位置或所缺组件 | 门禁 | 分类 | 两 rank 写入/读取 | 生成变化 | 恢复 | 结论 |',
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
        effect=('是' if all(w['effect'] for w in ws) else '否') if a.get('passed') else '—'
        restored=('是' if len(ws)==2 and all(w['restored'] for w in ws) else '未证实') if a else '—'
        lines.append('| '+' | '.join([n,d['selected'] or d['reason'],d['state'],d['category'],counts or '—',effect,restored,state])+' |')
    lines.extend(['','## 读取和效果','']+db.display())
    (OUT/(model+'-positions.md')).write_bytes(('\n'.join(lines)+'\n').encode())
    summary=dict(deployment=db.key,source=discovery,counts=status,classification=categories,dependencies=by_component.most_common(),
                 states=collections.Counter(d['state'] for d in decisions.values()),qualification_granted=False)
    (OUT/(model+'-positions.json')).write_bytes(pack(summary))
    print(model,status,categories)
if __name__=='__main__':
    write(sys.argv[1],sys.argv[2:],OUT/'capability-records.json')
