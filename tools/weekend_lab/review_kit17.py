"""Bind the exact V4.1 base kit to archived two-rank trials and the process grid."""
from v4_1214 import OUT,ROOT,BASE,sha,pack,json
import sys
K=OUT/'yellow-kit'
sys.path.insert(0,str(K))
from geometry import predict
from control import LOGITS,TP

def review():
    p=BASE/'dcat-blue-1214-v41-trial-r1'
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    files=read('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==h for k,h in files.items())
    state=read('state')
    assert state['closed'] and state['phase']=='FINISHED'
    manifest=(K/'SHA256SUMS').read_bytes()
    kit={name:h for h,name in (line.split() for line in manifest.decode().splitlines())}
    assert all(sha((K/k).read_bytes())==h for k,h in kit.items())
    for k,h in kit.items():
        if k.endswith('.whl') or k in ('control.py','geometry.py','trial_worker41.py'):assert files[k]==h
    grid=json.loads((ROOT/'.codex-tmp/kit-grid-17.json').read_bytes())
    assert all(kit[k]==h for k,h in grid['scripts'].items())
    assert len(grid['cases'])==24
    assert len({(a['model'],a['ep'],a['scenario']) for a in grid['cases']})==24
    for case in grid['cases']:
        assert len(set(case['pids']))==8 and case['paused']==(case['scenario']!='ok')
    summary=dict(model='v41',kit_sha256=sha(manifest),grid=grid,window=p.name,state=state,
      manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),qualification_granted=False,
      scope='TP2 EP2 dummy four layers. TP8 controls CPU only.',results={})
    boots={}
    for mode in (LOGITS,TP):
        r=read(mode+'-result')
        assert r['before']==r['after'] and len(r['before'])==len(r['fault'])==4
        assert r['geometry']==predict('v41',2,2)
        for op,expect in [('identity','idle'),('arm','armed'),('disarm','detached'),('clean','idle'),('verify','idle')]:
            rows=read(mode+'-'+op)['results']
            assert sorted(w['rank'] for w in rows)==[0,1]
            for w in rows:
                i=w['rank']
                assert boots.setdefault(i,w['boot'])==w['boot'] and w['ok'] and w['state']==expect
                assert w['geometry']==r['geometry'][i] and w['inflight']==0
                assert w['pins']==(2 if op=='arm' else 0)
                if op=='disarm':
                    c=w['counts']
                    assert c==r['events'][i] and c['writes']==c['reads']>0 and c['changed'] and not c['failures']
        summary['results'][mode]=r
    assert len(set(boots.values()))==2
    (OUT/'v41-base-review.json').write_bytes(pack(summary))
    print(summary['kit_sha256'],summary['manifest_sha256'])
if __name__=='__main__':review()
