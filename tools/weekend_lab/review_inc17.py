from v4_1214 import BASE,OUT,sha,pack,json,sys
sys.path[:0]=[str(OUT/'increment'),str(OUT/'yellow-kit')]
from rules17 import plan,verify
from geometry import predict
def review(model,rev):
    label='dcat-blue-1214-'+model+'-'+rev
    p=BASE/label
    def get(k):return json.loads((p/(k+'.json')).read_bytes())
    s=get('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==v for f,v in s.items())
    assert all(s[f]==v for f,v in json.loads((OUT/(label+'-input.json')).read_bytes())['files'].items())
    if rev.startswith('dsfield-'):
        from pack_ds17 import prepare,build
        import importlib.util
        first,extra=prepare()
        assert sha(build())==get('package')['package_sha256']
        assert all(s[n]==sha(b) for n,b in extra.items() if n.endswith(('.py','.json')))
        rules_file=BASE.parent/('v41-field-dev-'+sha(build())[:12])/'increment/rules17.py'
        assert sha(rules_file.read_bytes())==s['rules17.py']
        spec=importlib.util.spec_from_file_location('isolated_field_rules',rules_file)
        rules=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rules)
        cases,pin=rules.plan(model)
        check=rules.verify
    else:
        cases,pin=plan(model)
        check=verify
    assert pin==s[model+'.json'] and get('state')['closed']
    result=dict(name=label,state=get('state'),manifest=sha((p/'SHA256SUMS.json').read_bytes()),rows={},
                qualification_granted=False,scope='TP2 EP2 dummy incremental')
    boots={}
    for c in cases:
        i=c['row']
        prefix='row'+str(i)+'-'
        if prefix+'result.json' not in s:continue
        r=get(prefix+'result')
        assert r['row']==i and r['manifest']==pin and r['request']==c['request']
        assert r['variant']==c['variant'] and r['model']==model
        assert r['before']==r['after'] and not r['qualification_granted']
        session=None
        for op in ('identity','arm','disarm','clean','verify'):
            ranks=sorted(get(prefix+op)['results'],key=lambda x:x['rank'])
            assert [x['rank'] for x in ranks]==[0,1]
            for x,g in zip(ranks,predict(model,2,2)):
                if session is None:session=x['session']
                assert x['ok'] and session==x['session'] and x['op']==op and x['geometry']==g
                assert boots.setdefault(x['rank'],(x['boot'],x['pid']))==(x['boot'],x['pid'])
                assert x['idle']==(op in ('identity','verify','clean'))
                if 'target' in x:assert x['target']==r['site']
            if op=='disarm':
                check(ranks,c,2)
                assert [x['counts'] for x in ranks]==r['counts']
        result['rows'][i]=r
    result['completed']=len(cases)==len(result['rows']) and result['state']['phase']=='FINISHED'
    if not result['completed'] and (p/'failure.txt').exists():result['failure']=(p/'failure.txt').read_text()
    for k in ['nz17','layout17']:
        if k+'.json' in s:result[k]=get(k)
    (OUT/(label+'-review.json')).write_bytes(pack(result))
    print(label,result['completed'],list(result['rows']),result.get('failure','')[-420:])
if __name__=='__main__':review(*sys.argv[1:3])
