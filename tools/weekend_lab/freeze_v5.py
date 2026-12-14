"""Freeze five-state decisions against immutable discovery. Never overwrite a forecast."""
from v4_1214 import ROOT,OUT,BASE,sha,pack,sys,json,D
from collections import Counter
sys.path.insert(0,str(ROOT))
from dcatpfi_tools import position_matcher as matcher

def predict(model,stage):
    src=BASE/('dcat-blue-1214-'+model+'-discovery-r2')
    meta=OUT/'prediction-v4p1'/(model+'.json')
    old=json.loads(meta.read_bytes())
    manifest=src/'SHA256SUMS.json'
    assert sha(manifest.read_bytes())==old['discovery']
    for name,h in json.loads(manifest.read_bytes()).items():assert sha((src/name).read_bytes())==h
    workers=json.loads((src/'census14-end.json').read_bytes())
    assert all(w['detached'] and w['params'] and w['modules'] for w in workers)
    import runpy
    recipes=runpy.run_path(str(ROOT/'fault_injection/b3/entry_contract_catalog.py'))['REGISTRY']['recipes']
    assert sha(pack(recipes))==old['registry']
    cfg=matcher.profile(json.loads((src/'config.json').read_bytes()),json.loads((src/'launch.json').read_bytes()))
    rows=matcher.match(recipes,workers,2,cfg,stage)
    return dict(model=model,discovery=old['discovery'],stage=stage,profile=cfg,
                matcher=sha((ROOT/'dcatpfi_tools/position_matcher.py').read_bytes()),
                registry=old['registry'],rows=rows,counts=Counter(v['state'] for v in rows.values())),recipes

def freeze(stage):
    folder=OUT/('prediction-v5-'+str(stage))
    folder.mkdir(exist_ok=True)
    def save(f,data):
        path=folder/f
        if path.exists():assert path.read_bytes()==data,'IMMUTABLE_FORECAST'
        else:path.write_bytes(data)
    hashes=[]
    for m in ('v41','v4'):
        p,_=predict(m,stage)
        raw=pack(p)
        save(m+'.json',raw)
        hashes.append(sha(raw)+'  '+m+'.json')
        print(m,p['counts'],sum(len(x['trials']) for x in p['rows'].values()),sha(raw))
        lines=['# '+m+' · 静态识别 · '+str(stage),'','| 配方 | 状态 | 适配成本 | 待实测位置或发现线索 |','|---|---|---|---|']
        seen=set()
        for n,v in p['rows'].items():
            choices=v['trials']
            details='，'.join(choices) if choices else v['reason']
            lines.append('| '+' | '.join([n,v['state'],v['category'],details])+' |')
        lines.extend(['','## 缺少匹配器的角色',''])
        for x in p['rows'].values():
            role=x['role']
            if x['state']!='NO_MATCHER' or role in seen:continue
            seen.add(role)
            lines.append('- '+role+' · '+x['reason']+' · '+('、'.join(x['possible']) or '未找到'))
        save(m+'.md',('\n'.join(lines)+'\n').encode())
    save('SHA256SUMS',('\n'.join(hashes)+'\n').encode())
if __name__=='__main__':freeze(int(sys.argv[1]))
