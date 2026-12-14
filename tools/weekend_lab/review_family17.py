"""Independent rank, identity, reader and byte restoration checks from the archive."""
from v4_1214 import OUT,BASE,pack,sha,json,sys
from quant17 import LOCK
def review(key,rev):
    label=f'dcat-blue-1214-{key}-{rev}'
    p=BASE/label
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==h for k,h in sums.items())
    plan=json.loads((OUT/(label+'-input.json')).read_bytes())
    assert all(sums[k]==v for k,v in plan['files'].items())
    s=read('state')
    assert s['closed']
    result=dict(window=label,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),state=s,
                passed=False,qualification_granted=False)
    if key in LOCK:
        mapping=read('mapping')
        assert mapping['source']==LOCK[key]
        assert all(sums[k]==v for k,v in mapping['projected_sha256'].items())
        result['mapping']=mapping
    if s['phase']=='FINISHED' and '20-inject-result.json' in sums and read('20-inject-result')['ok']:
        def get(k):return read('20-'+k)
        def reply(k):
            r=get(k)
            assert r['usage']['prompt_tokens']==64 and r['usage']['completion_tokens']==1
            assert len(r['choices'])==1
            return r['choices'][0]['token_ids']
        ids={}
        def ranks(k):
            r=get(k)
            assert sorted(x['rank'] for x in r)==[0,1]
            for x in r:
                assert not x.get('error') and x['tp']==x['ep']==[0,1]
                assert ids.setdefault(x['rank'],x['pid'])==x['pid']
                if k.endswith('-audit'):assert x['idle']
            return sorted(r,key=lambda x:x['rank'])
        assert get('request')['prompt']==[30+i%170 for i in range(64)]
        b=reply('base')
        assert b==reply('repeat')==reply('observe')==reply('observe-after')==reply('inject-after')
        ranks('initial-audit')
        seen={}
        for stage in ('observe','inject'):
            active=int(stage=='inject')
            assert get(stage+'-result')['ok']
            arms=ranks(stage+'-'+stage)
            r=ranks(stage+'-close')
            ranks(stage+'-audit')
            assert r[0]['site']==r[1]['site']
            for x,a in zip(r,arms):
                assert x['site']==a['site'] and x['owner']==a['owner']==label+'-20-'+stage
                assert x['restored'] and x['lease']==0 and x['calls']==x['reads']==1 and x['writes']==active
                assert x['before']==x['restored_sha'] and x['original']!=x['donor']
                i=x['rank']
                if active:
                    o=seen[i]
                    assert x['changed']>0 and x['reader_sha']==o['donor'] and x['input_sha']!=x['before']
                    assert x['before']==o['before'] and x['site']==o['site']
                    assert x['output']==x['ref']==o['ref'] and x['output']!=o['output']
                else:
                    assert x['input_sha']==x['before'] and x['reader_sha']==x['original'] and not x['changed']
                    assert x['output']!=x['ref']
                    seen[i]=x
            result[stage]=r
        result.update(passed=True,tokens=[b,reply('inject'),reply('inject-after')],pids=ids)
    else:
        for filename in ['failure.txt','20-failure.json','20-observe-observe.json','20-inject-inject.json']:
            if filename in sums:result[filename]=(p/filename).read_text(encoding='utf-8')
        if 'server.log' in sums:
            import re
            log=(p/'server.log').read_text(encoding='utf-8',errors='replace')
            stack=log.find('Traceback (most recent call last)')
            if stack!=-1:result['traceback']=re.sub(r'\x1b\[[0-9;]*m','',log[stack:])
    (OUT/(label+'-review.json')).write_bytes(pack(result))
    print(key,result['passed'],s['elapsed'],result.get('tokens'),[v.get('changed') for v in result.get('inject',[])])
if __name__=='__main__':review(*sys.argv[1:3])
