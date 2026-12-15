"""Replay the exact host proof rules shipped in the independent V4.1 archive."""
from v4_1214 import BASE,OUT,ROOT,sha,pack,json,sys
import io,zipfile
from pathlib import Path

def review(rev):
    assert rev.startswith('dspair-')
    label='dcat-blue-1214-v41-'+rev
    p=BASE/label
    def get(n):return json.loads((p/(n+'.json')).read_bytes())
    h=get('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==v for k,v in h.items())
    assert all(h[k]==v for k,v in json.loads((OUT/(label+'-input.json')).read_bytes())['files'].items())
    assert get('state')['closed']
    pin=get('package')['package_sha256']
    folder=ROOT/'.codex-tmp'/('v41-pair-dev-'+pin[:12])
    blob=folder.with_suffix('.zip').read_bytes()
    assert sha(blob)==pin
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for k in z.namelist():
            prefix,n=k.split('/')
            assert (folder/k).read_bytes()==z.read(k)
            if prefix=='increment' and n.endswith(('.py','.json')) and not n.startswith('test_'):
                assert h[n]==sha(z.read(k))
    sys.path[:0]=[str(folder/'increment'),str(folder/'yellow-kit')]
    from pair_protocol17 import validate_pair
    from rules17 import plan,verify
    from geometry import predict
    cases,manifest=plan('v41')
    assert len(cases)==25 and h['v41.json']==manifest
    seen={}
    out=dict(label=label,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),zip_sha256=pin,
             state=get('state'),tp=2,ep=2,dummy=True,rows={},qualification_granted=False)
    for c in cases:
        row=c['row']
        key='row'+str(row)+'-'
        if key+'result.json' not in h:continue
        rec=get(key+'result')
        assert rec['row']==row and rec['manifest']==manifest and not rec['qualification_granted']
        assert rec['variant']==c['variant'] and rec['request']==c['request']
        def token(k):
            t=get(key+k)
            assert t['usage']['prompt_tokens']==len(c['request']['prompt']) and t['usage']['completion_tokens']==1
            x,=t['choices']
            y,=x['token_ids']
            return y
        assert rec['before']==token('base')==token('repeat')==token('after')==rec['after']
        assert rec['fault']==token('fault')
        paired=c['adapter']=='paired'
        if paired:assert token('control-fault')==token('control-after')==rec['before']
        session=None
        for tag in (['control-',''] if paired else ['']):
            for op in ('identity','arm','disarm','clean','verify'):
                ranks=sorted(get(key+tag+op)['results'],key=lambda x:x['rank'])
                assert [r['rank'] for r in ranks]==[0,1]
                for w,g in zip(ranks,predict('v41',2,2)):
                    if session is None:session=w['session']
                    assert w['ok'] and w['session']==session and w['geometry']==g and w['op']==op
                    assert seen.setdefault(w['rank'],(w['pid'],w['boot']))==(w['pid'],w['boot'])
                    assert w['idle']==(op in ('identity','clean','verify'))
                    if op in ('identity','verify','arm'):assert w['target']==rec['site']
                if op=='disarm':
                    assert [w['counts'] for w in ranks]==rec['control' if tag else 'counts']
                    if paired:
                        for w,b in zip(ranks,rec['control']):
                            r=w['counts']
                            assert r['owner']==session and r['site']==rec['site']['site']
                            validate_pair(row,r,b,not tag)
                    else:verify(ranks,c,2)
        out['rows'][row]=dict(site=rec['site'],before=rec['before'],fault=rec['fault'],after=rec['after'],
            variant=c['variant'],paired=paired,counts=[[r['writes'],r['reads'],r['changed']] for r in rec['counts']],
            proof_sha256=h[key+'result.json'])
    out['complete']=len(out['rows'])==25 and out['state']['phase']=='FINISHED'
    print(out['state'],out['complete'],list(out['rows']))
    (OUT/(label+'-review.json')).write_bytes(pack(out))
if __name__=='__main__':review(sys.argv[1])
