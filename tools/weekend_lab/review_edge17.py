"""Verify read-only attention traces and the independent controlled W8A8 fixture."""
from v4_1214 import BASE,OUT,sha,pack,json,sys

def check_fixture(w,b,live):
    assert w['fixture']=='int8-private-173-179' and not w.get('gap')
    assert w['calls']==w['reads']==w['gate_calls']==w['down_calls']==1
    assert w['writes']==int(live) and w['changed']==(w['delta'] if live else 0)
    assert w['gate_before']==w['gate_after'] and w['down_before']==w['down_after']
    assert w['gate_out']==w['gate_used'] and w['gate_nonzero'] and w['nz'] and w['delta']>0
    assert w['finite'] and w['before']!=w['oracle'] and w['operand_scale']==w['scale']
    assert w['used']==w['operand']==(w['oracle'] if live else w['before'])
    assert w['consumers']==['npu_quant_matmul']
    for k in ('gate_hash','down_hash','gate_before','down_before','gate_scale','down_scale','x',
              'gate_out','activation_scale','before','scale','oracle','site','delta'):
        assert w[k]==b[k],k
    assert (w['output']!=b['output'])==live

def review(m,rev):
    assert (m=='v41' and rev.startswith(('dsedge-','dsmlp-'))) or (m=='q4' and rev.startswith('qboundary-'))
    q=m=='q4'
    label='dcat-blue-1214-'+m+'-'+rev
    p=BASE/label
    def get(k):return json.loads((p/(k+'.json')).read_bytes())
    h=get('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==v for k,v in h.items())
    freeze=json.loads((OUT/(label+'-input.json')).read_bytes())
    assert all(h[k]==v for k,v in freeze['files'].items())
    assert get('state')['closed'] and freeze['image'] in get('launch')
    out=dict(name=label,state=get('state'),manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),
             image=freeze['image'],dummy=not q,qualification_granted=False,windows={})
    ids={}
    def ranks(k):
        x=sorted(get(prefix+k),key=lambda w:w['rank'])
        assert [w['rank'] for w in x]==[0,1]
        for w in x:
            assert ids.setdefault(w['rank'],w['pid'])==w['pid'] and not w.get('error')
            assert w['tp']==[0,1] and w['ep']==([w['rank']] if q else [0,1])
            if k.endswith('audit') or k=='before':assert w['idle'] is True
        return x
    def choice(k,n,count):
        resp=get(prefix+k)
        assert resp['usage']['prompt_tokens']==n and resp['usage']['completion_tokens']==count
        c,=resp['choices']
        assert len(c['token_ids'])==count
        return c['token_ids']
    for mode in (() if q else (3,39) if rev.startswith('dsmlp-') else (3,)):
        prefix=str(mode)+'-'
        key='fixture' if mode==3 else 'narrow'
        if prefix+'inject-result.json' in h and get(prefix+'inject-result')['ok']:
            ranks('initial-audit')
            base=choice('base',64,1)
            assert base==choice('repeat',64,1)
            f=out[key]=dict(base=base)
            for stage in ['observe','inject']:
                y=choice(stage,64,1)
                ranks(stage+'-audit')
                end=f[stage]=ranks(stage+'-close')
                for x,a,b in zip(end,ranks(stage+'-'+stage),f['observe']):
                    assert x['owner']==a['owner']==label+'-'+prefix+stage
                    assert x['mode']==mode and x['phase']==stage and x['restored'] and not x['bytes_check']
                    if rev.startswith('dsmlp-'):
                        from validate_mlp17 import check_mlp
                        check_mlp(x,b,stage=='inject',fixture=True)
                    else:check_fixture(x,b,stage=='inject')
                assert choice(stage+'-after',64,1)==base
                if stage=='observe':assert y==base
                else:f['fault']=y
            print('W8A8',[(w['changed'],w['shape']) for w in f['inject']])
        elif prefix+'observe-close.json' in h:out[key+'_gap']=ranks('observe-close')
    for size in [128,512,2304]:
        prefix=str(size)+'-'
        if prefix+'observe-close.json' not in h:continue
        ranks('before' if q else 'initial-audit')
        n=size-1
        base=choice('base',n,4)
        assert choice('observe',n,4)==choice('observe-health' if q else 'observe-after',n,4)==base
        if not q:assert base==choice('repeat',n,4)
        ranks('observe-audit')
        data=ranks('observe-close')
        for x,a in zip(data,ranks('observe-arm' if q else 'observe-observe')):
            assert x['owner']==a['owner']==label+'-'+prefix+'observe' and x['mode']==33
            assert not x['writes'] and not x['changed'] and x['restored'] and not x.get('proof') and not x.get('bytes_check')
            if q:
                assert x['calls']==len(x['steps'])==4 and all(not y['pcp'] and y['result_matches_out'] for y in x['steps'])
                assert x['steps'][0]['n']==n and x['reads']==sum(len(y['dispatch']) for y in x['steps'])
                for i,y in enumerate(x['steps'][1:],size):
                    assert y['n']==1 and y['length']==i and y['logical']==[i-1] and y['request']==[0]
                    assert y['k']==y['v'] and y['k']['shape'][1:]==[128,1,256]
                    pages=y['pages']
                    assert len(set(pages))==len(pages)==(i+127)//128
                    assert all(0<t<y['k']['shape'][0] for t in pages)
                    assert y['slots']==[128*pages[-1]+(i-1)%128]
                    d,=y['dispatch']
                    assert d['used']==[i] and d['cu_q']==[0,1] and d['layout']=='PA_BBND'
                    assert d['block_size']==[1,4] and d['explicit_out'] and d['aliases']
                    assert d['query']['shape']==d['returned']['shape']==[1,8,256]
                    assert d['lse']['shape']==[0]
                assert len(x['steps'][1]['pages'])+1==len(x['steps'][2]['pages'])
            else:
                assert len(x['steps'])==x['calls']==x['reads']>0
                assert all(s['result']==s['q'] for s in x['steps'])
        out['windows'][size]=dict(tokens=base,ranks=data)
        print(size,[(w['calls'],w['reads'],list(w['ops'])[:6]) for w in data])
    out['complete']=out['state']['phase']=='FINISHED' and len(out['windows'])==3 and (q or 'fixture' in out) and (not rev.startswith('dsmlp-') or 'narrow' in out)
    (OUT/(label+'-review.json')).write_bytes(pack(out))
    print(out['state'],out['complete'])
if __name__=='__main__':review(*sys.argv[1:3])
