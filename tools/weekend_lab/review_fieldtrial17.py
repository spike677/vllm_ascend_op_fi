"""Review device association, raw requests and cleanup from the field driver smoke."""
from q4_field17 import crosscheck,canonical,digest,PIN
from v4_1214 import BASE,OUT,sha,pack,json,sys
from pack_field17 import build
def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def get(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=get('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==h for k,h in sums.items())
    assert all(sums[k]==h for k,h in json.loads((OUT/(name+'-input.json')).read_bytes())['files'].items())
    assert get('state')['closed']
    if get('state')['phase']!='FINISHED':
        print((p/'failure.txt').read_text()[-860:])
        return
    h=sha(build())
    assert h==json.loads((OUT/'q4-field17-install.json').read_bytes())['zip_sha256']
    assert any('field-'+h[:16]+':/kit:ro' in k for k in get('launch'))
    pin=get('field')
    a=pin['workers']
    crosscheck(pin['host'],a,pin)
    assert pin['host']['image']==PIN and pin['host']['matches_blue_artifacts']
    assert sorted(x['device'] for x in a)==['/dev/davinci2','/dev/davinci5']
    def raw(k):return get('return-18-'+k)
    assert all(sums['return-18-'+k]==v for k,v in raw('SHA256SUMS').items())
    assert raw('result')['complete'] and raw('result')['reviewed_sha']==digest(canonical(pin))
    sessions={}
    for phase in ['observe','inject']:
        label='18-'+phase
        for op in ('arm','close','audit'):
            rows=sorted(raw(label+'-'+op),key=lambda w:w['rank'])
            assert len(rows)==2
            for x,b in zip(rows,a):
                assert (x['pid'],x['rank'])==(b['pid'],b['rank']) and not x.get('error')
                if op=='audit':assert x['idle']
                else:assert x['owner']=='field-'+digest(canonical(pin))[:16]+'-'+label
                if op=='close':
                    assert x['restored'] and x['reads']>0 and x['site']
                    if phase=='inject':assert x['changed']>0 and x['writes']>0
                    else:assert x['writes']==x['changed']==0
            if op=='close':sessions[phase]=rows
        assert raw(label+'-comparison')['hit']
    names=['base0','base1','base2','18-observe','18-observe-health','18-inject','18-inject-health']
    assert len({raw(k)['id'] for k in names})==len(names)
    tokens={k:raw(k)['choices'][0]['token_ids'] for k in names}
    assert all(len(v)==4 for v in tokens.values())
    assert all(tokens[k]==tokens['base0'] for k in names if k!='18-inject')
    result=dict(window=name,manifest=sums['return-18-SHA256SUMS.json'],archive=sha((p/'SHA256SUMS.json').read_bytes()),
        package_sha256=h,identity=pin,receipts=sessions,tokens=tokens,qualification_granted=False)
    (OUT/(name+'-review.json')).write_bytes(pack(result))
    print(name,h,tokens)
if __name__=='__main__':review(sys.argv[1])
