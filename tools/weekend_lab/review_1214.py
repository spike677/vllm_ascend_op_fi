"""Compare all blue receipts to pinned inputs. Does not register any item."""
import sys,json
from v4_1214 import BASE, P,OUT,pack,sha
kit=OUT/'yellow-kit'
sys.path.insert(0,str(kit))
from geometry import predict
from control import LOGITS,TP

def load(folder,name):return json.loads((folder/(name+'.json')).read_bytes())

def review(model,rev):
    raw=BASE/('dcat-blue-1214-'+model+'-'+rev)
    plan=load(OUT,raw.name+'-input')
    files=load(raw,'SHA256SUMS')
    for k,v in files.items():assert sha((raw/k).read_bytes())==v
    for k,v in plan['files'].items():assert files[k]==v
    if model=='v41':assert files['trial_worker41.py']==sha((kit/'trial_worker41.py').read_bytes())
    for f in list(kit.glob('*.whl'))+[kit/k for k in ('trial_worker.py','control.py','geometry.py')]:
        assert files[f.name]==sha(f.read_bytes())
    state=load(raw,'state')
    assert state['closed'] and state['phase']=='FINISHED'
    assert load(OUT,'cpu-grid')['scripts']['control.py']==files['control.py']
    records={}
    for mode in [LOGITS,TP]:
        item=load(raw,mode+'-result')
        assert item['before']==item['after'] and item['geometry']==predict(model,2,2)
        assert len(item['events'])==2
        boots=None
        for op in ['identity','arm','disarm','clean','verify']:
            rows=sorted(load(raw,mode+'-'+op)['results'],key=lambda r:r['rank'])
            ids=[r['boot'] for r in rows]
            assert len(set(ids))==2 and (boots is None or boots==ids)
            boots=ids
            assert all(r['ok'] and r['pins']==(2 if op=='arm' else 0) and r['inflight']==0 for r in rows)
            if op=='disarm':
                assert [r['counts'] for r in rows]==item['events']
                for r in rows:
                    c=r['counts']
                    assert c['reads']==c['writes']==len(r['detail']['events'])>0
                    assert not c['failures'] and c['changed']>0
                item['direct_calls']=[r['detail']['bypass'] for r in rows]
        item['changed_unit']='bytes'
        records[mode]=item
    old=load(P,'official-'+model+'-forecast-r1')
    assert len(old['rows'])==67
    open_r1={r['internal_name'] for r in old['rows'] if r['state']=='EXPECTED_OPEN'}
    assert open_r1<=records.keys()
    for row in old['rows']:
        name=row['internal_name']
        if name in records:
            row.update(state='EXPECTED_OPEN',a3_path=name==TP,
                       reason='TP all_reduce may be bypassed by A3 communication fusion' if name==TP else 'Gathered logits consumed by greedy sampling',
                       qualification_granted=False)
    return dict(schema=2,model=model,scope='Dedicated development extension, no product admission',qualification_granted=False,
                prediction_source_r1=sha((P/f'official-{model}-forecast-r1.json').read_bytes()),a3_image=old['image'],a3_digest=old['digest'],
                a3_profile=old['deployment'],blue_image=plan['image'],blue_receipt=sha((raw/'SHA256SUMS.json').read_bytes()),state=state,
                trial=records,tp8_ep8=predict(model,8,8),tp8_ep1=predict(model,8,1),rows=old['rows'],
                only_on_yellow=['A3-dependent TP entry and EP route','Eight live workers, drain and groups','Actual weight loading and output effects'])

if __name__=='__main__':
    result=review(*sys.argv[1:3])
    output=OUT/(result['model']+'-trial-forecast-r2.json')
    if output.exists():assert output.read_bytes()==pack(result)
    output.write_bytes(pack(result))
    print(result['model'],sha(pack(result)))
