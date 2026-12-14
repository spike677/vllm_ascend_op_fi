"""Review original chat replies, visual operand identities, consumer and teardown."""
import base64,json,sys
from axes17 import axes
from v4_1214 import BASE,OUT,sha,pack

def check(mode,s,live):
    assert s['original_preserved'] and s['reader']=='aten.add.Tensor'
    n=s['incoming'][0]
    assert n>0 and s['incoming']==[n,3,2,16,16] and s['shape']==[n,1152,1,1,1]
    extent=31 if live and mode==17 else 16
    assert s['actual']==[n,3,2,extent,extent]
    assert len(s['before'])==len(s['used'])==3
    assert len(s['sum'])==len(s['output'])==64
    altered=[a!=b for a,b in zip(s['before'],s['used'])]
    assert altered==([True,True,True] if mode==16 else [True,False,False]) if live else not any(altered)
    if mode==16 and live:assert s['dtype']=='torch.float16'

def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    h=read('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==v for f,v in h.items())
    plan=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(h[f]==v for f,v in plan['files'].items())
    state=read('state')
    assert state['closed']
    recipe=read('qkv-site')
    assert recipe['rows']==[16,17,32]
    url=read('request')['messages'][0]['content'][0]['image_url']['url']
    assert sha(base64.b64decode(url.split(',')[1],validate=True))==recipe['image']['encoded_sha256']
    report=dict(window=name,state=state,rows={},manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),
        image=recipe['image'],qualification_granted=False)
    if 'failure.txt' in h:report['failure']=(p/'failure.txt').read_text()[-900:]
    def reply(tag):
        v,=read(tag+'-chat')['choices']
        assert len(v['token_ids'])==len(v['logprobs']['content'])==4
        return v
    ids={}
    for i in recipe['rows']:
        k=str(i)+'-'
        if k+'inject-comparison.json' not in h:
            report['rows'][i]=dict(accepted=False,description='缺完整图像试验',gap='未完成写入到恢复的闭环',next='复核首错和图片实际调用')
            for key in ['refusal','observe-close','inject-close']:
                if k+key+'.json' in h:report['rows'][i][key]=read(k+key)
            continue
        def ranks(tag):
            rows=sorted(read(k+tag),key=lambda w:w['rank'])
            assert [w['rank'] for w in rows]==[0,1]
            for w in rows:
                assert w['tp']==[0,1] and not w['ep_enabled'] and not w.get('error')
                assert ids.setdefault(w['rank'],w['pid'])==w['pid']
            return rows
        assert all(w['idle'] for w in ranks('before'))
        site='visual.patch_embed.proj'
        assert all(w['site']==site for w in ranks('preflight'))
        traces={}
        for phase in ('observe','inject'):
            live=phase=='inject'
            end=ranks(phase+'-close')
            traces[phase]=end
            assert all(w['idle'] for w in ranks(phase+'-audit'))
            for w,a in zip(end,ranks(phase+'-arm')):
                assert w['owner']==a['owner']==name+'-'+k+phase and w['mode']==i and w['site']==site
                assert w['restored'] and w['reads']==w['calls']==len(w['steps'])==1
                assert bool(w['changed'])==live and w['writes']==int(live)
                check(i,w['steps'][0],live)
        for a,b in zip(traces['observe'],traces['inject']):
            x,y=a['steps'][0],b['steps'][0]
            assert x['before']==y['before'] and x['output']!=y['output'] and x['sum']!=y['sum']
        controls=[reply('base'+str(z)) for z in range(3)]+[reply(k+'observe'),reply(k+'observe-health')]
        fault=reply(k+'inject')
        off=reply(k+'inject-health')
        # Baseline equality stays separate. For service health, look for persistence
        # and a match to a successful response from before any injection.
        strict=all(t['token_ids']==off['token_ids'] for t in controls)
        baseline_equal=all(t['token_ids']==off['token_ids'] for t in controls[:3])
        prior=[tag for tag in ('warm','base0','base1','base2') if reply(tag)['token_ids']==off['token_ids']]
        normal=off['finish_reason']=='length' and bool(off['message'].get('content'))
        restored=normal and bool(prior) and (baseline_equal or off['token_ids']!=fault['token_ids'])
        exact=all(t['logprobs']==off['logprobs'] for t in controls)
        changed=all(t['token_ids']!=fault['token_ids'] for t in controls)
        note={16:'卷积使用低精度操作数，硬件累加位宽未测',17:'空间边界补零，时间轴不变',32:'E4M3 仅作用于输入'}[i]
        report['rows'][i]=dict(accepted=restored,site=site,description='相同输入和权重，卷积及位置加法结果变化',
            gap='' if restored else '回答恢复未证实',next='现场核验视觉塔' if restored else '对照多次无注入基线',
            internal_restored=True,service_recovered=restored,baseline_tokens_equal=baseline_equal,
            matches_all_controls=strict,off_matches_before_injection=prior,exact_probability=exact,
            evidence=traces,base=[x['token_ids'] for x in controls],fault=fault['token_ids'],after=off['token_ids'],
            axes=axes('双 rank 写入、消费通过',note,'token '+('变化' if changed else '变化未证实'),
                '撤销审计通过，'+('新请求正常，' if restored else '新请求待核，')+
                ('与三次基线 token 相同' if baseline_equal else '与三次基线不同，仅与预热相同')+('，概率一致' if exact else '，概率有差异'),True,changed,restored))
    (OUT/(name+'-review.json')).write_bytes(pack(report))
    print(state,[(k,r.get('axes',r['gap'])) for k,r in report['rows'].items()])
if __name__=='__main__':review(sys.argv[1])
