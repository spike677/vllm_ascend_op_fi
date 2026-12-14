"""Re-evaluate saved CLI, Worker, and post-clean receipts off-device."""
from v4_1214 import OUT,BASE,json,sha,pack,sys
import q4_product as gdn,q4_qsa_trial as qsa
from pathlib import Path

def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def get(k):return json.loads((p/(k+'.json')).read_bytes())
    state=get('state')
    assert state['closed']
    sums=get('SHA256SUMS')
    for k,h in sums.items():assert sha((p/k).read_bytes())==h
    frozen=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(sums[k]==v for k,v in frozen['files'].items())
    plan=get('plan')
    expected=(OUT/('q4-survey-r4-bindings-v4.json' if rev=='qproduct-r4' else 'q4-survey-r4-bindings-v3.json')).read_bytes()
    assert plan['forecast_sha256']==sha(expected)
    required={**gdn.NAMES,**qsa.NAMES}
    by_name={v:k for k,v in required.items()}
    assert set(by_name)<=set(plan['targets'])
    result=dict(window=name,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),elapsed=state['elapsed'],
        phase=state['phase'],identity=plan['identity'],passed={},pending={},qualification_granted=False)
    for key,target in plan['targets'].items():
        def load(action):return get(key+'-'+action)
        if key+'-comparison.json' not in sums:
            if 'excluded.json' in sums and key in get('excluded'):
                result['pending'][key]=get('excluded')[key]
            else:
                result['pending'][key]=get('trial-failures').get(key,'未完成') if 'trial-failures.json' in sums else '未完成'
            continue
        for action in ('inject','query','clean'):
            doc=load(action)
            process=load(action+'-process')
            assert process['rc']==0 and doc['exit_code']==0 and doc['command']['verb']==action and doc['public_name']==target['public']
        clean=load('clean')
        assert clean['recovery_proven'] and clean['state_recovery'] and clean['health_check']['passed']
        audit=load('audit')
        assert sorted(r['rank'] for r in audit)==[0,1]
        for r in audit:
            a=r['value'].get('audit',r['value'])
            assert r['ok'] and a['owner'] is None and not a['recovery_required']
            assert not any(a[k] for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending'))
        final=dict(ranks=[dict(w,value=w['value']['final']) for w in clean['ranks']])
        counts=[]
        for status in (load('query'),final):
            data={}
            for r in status['ranks']:
                v=r['value']
                assert r['ok'] and v['recipe']['name']==key and not v['failure']
                assert v['request_count']==2 and v['targets']
                assert all(t['applied']>0 and t['consumed']>0 and not t['failed'] for t in v['targets'])
                data[str(r['rank'])]=[sum(t[k] for t in v['targets']) for k in ('applied','consumed','failed')]
            assert sorted(data)==['0','1']
            counts.append(data)
            if key in by_name:(qsa if key in qsa.NAMES.values() else gdn).verify(status,by_name[key])
        assert counts[0]==counts[1]
        c=load('comparison')
        before=[get('plain'+str(i))['choices'][0] for i in range(3)]
        assert c['stable']==(before[0]==before[1]==before[2])
        assert c['exact']==(before[0]==load('health')['choices'][0])
        assert not c['stable'] or c['exact']
        result['passed'][key]=dict(counts=counts[0],audit='idle',comparison=c,
            evidence={v:sums[key+'-'+v+'.json'] for v in ('inject','query','clean','health','audit')})
    result['specialists']=sorted(set(by_name)&set(result['passed']))
    result['complete']=state['phase']=='FINISHED' and not result['pending']
    result['exact']=result['complete'] and all(v['comparison']['stable'] and v['comparison']['exact'] for v in result['passed'].values())
    f=OUT/(name+'-review.json')
    if f.exists():assert f.read_bytes()==pack(result)
    else:f.write_bytes(pack(result))
    print(state,len(result['passed']),result['specialists'],result['exact'],result['manifest_sha256'])
if __name__=='__main__':review(sys.argv[1])
