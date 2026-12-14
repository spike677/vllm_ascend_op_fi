"""Reconstruct each request and check both rank journals before counting an intervention."""
from v4_1214 import BASE,OUT,sha,pack,json,sys
from axes17 import axes
import math

def verify_step(mode,w,live):
    assert w['reads']==w['calls']==1 and w['writes']==int(live)
    assert (w['changed']>0)==live
    s,=w['steps']
    if mode==28:
        assert s['reader']=='aten::mul' and s['valid']==[0] and not s['pcp']
        assert s['slot']>=0 and s['denominator']==1+int(live)
        assert s['before']==s['normal']!=s['replay']
        assert s['used']==s['replay' if live else 'normal']
        n=s['num_tokens']
        assert 1<n<=128 and len(w['decode'])==3
        for i,d in enumerate(w['decode'],n):
            assert d['logical']==[i] and d['request']==[0] and d['length']==[i+1]
            assert d['k_shape'][1:]==[128,1,256] and d['pages']==[s['slot']//128]
    elif mode==23:
        assert s['reader']=='tp.all_gather' and s['inf'] is live and s['k']==2048
        assert math.isfinite(s['original']) and 0<=s['fp_sum_bound']<3e38
        assert (s['used']!=s['original_hash'])==live
    else:raise AssertionError(mode)
    assert s['output']

def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==h for f,h in sums.items())
    frozen=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(sums[f]==h for f,h in frozen['files'].items())
    state=read('state')
    assert state['closed'] and read('qkv-site')['observe_only']==[24]
    evidence=dict(window=name,state=state,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),
                  rows={},observations={},qualification_granted=False,full_logits=False)
    pids={}
    ids=set()
    def reply(label):
        r=read(label)
        assert r['id'] and r['id'] not in ids
        ids.add(r['id'])
        x,=r['choices']
        assert len(x['token_ids'])==4
        return dict(id=r['id'],tokens=x['token_ids'],text=x['text'])
    controls=[reply('base'+str(i)) for i in range(3)]
    evidence['controls']=controls
    for mode in [24,28,23]:
        prefix=str(mode)+'-'
        def ranks(k):
            rows=sorted(read(prefix+k),key=lambda w:w['rank'])
            assert [w['rank'] for w in rows]==[0,1]
            for w in rows:
                rank=w['rank']
                assert pids.setdefault(rank,w['pid'])==w['pid'] and not w.get('error')
                assert w['tp']==[0,1] and w['tp_rank']==rank and not w['ep_enabled']
            assert len(set(pids.values()))==2
            return rows
        if prefix+'before.json' not in sums:break
        assert all(w['idle'] for w in ranks('before'))
        obs=evidence['observations'][mode]={}
        if prefix+'refusal.json' in sums:
            obs['refusal']=read(prefix+'refusal')
            continue
        a,b=ranks('preflight')
        assert a['idle'] and b['idle'] and a['site']==b['site']
        for phase in (['observe'] if mode==24 else ['observe','inject']):
            label=prefix+phase
            if label+'-comparison.json' not in sums:break
            live=phase=='inject'
            end=ranks(phase+'-close')
            assert all(w['idle'] for w in ranks(phase+'-audit'))
            result=reply(label)
            after=reply(label+'-health')
            obs[phase]=dict(end=end,request=result,health=after)
            for w,arm in zip(end,ranks(phase+'-arm')):
                assert arm['idle'] and not w['idle'] and w['mode']==arm['mode']==mode
                assert w['site']==arm['site']==a['site'] and w['owner']==arm['owner']==name+'-'+label
                assert w['restored'] and not w.get('pending') and w['proof']==[]
            if not read(label+'-comparison')['hit']:break
            assert all(not w.get('rejected') for w in end)
            if mode==24:
                obs['random']=reply('24-random')
                assert all(w['calls']==w['reads']==8 and not w['writes'] and not w['changed'] for w in end)
                assert end[0]['sampling_function']==end[1]['sampling_function']
                continue
            for w in end:verify_step(mode,w,live)
            if mode==23:assert end[0]['steps'][0]['output']==end[1]['steps'][0]['output']
            if not live:continue
            refs=controls+[obs['observe']['request'],obs['observe']['health']]
            changed=all(result['text']!=x['text'] for x in refs)
            exact=all(after['tokens']==x['tokens'] for x in refs)
            method='首个因果行复算分母，归一化后接入门控' if mode==28 else '词表投影单列置 Inf，TP 聚合消费'
            gap='验证首行等效重放，融合算子内部未改动' if mode==28 else '输出代理，未证明 GEMM 内部溢出'
            evidence['rows'][mode]=dict(site=a['site'],accepted=exact,description=method,
                gap=gap,next='核对实际内核中间值与原始故障条件',
                axes=axes('双 rank 写入和读取通过',gap,'文字'+('变化' if changed else '未证实变化'),
                          '清除后空闲，4 token '+('一致' if exact else '需复核'),True,changed,exact))
    if 'failure.txt' in sums:evidence['failure']=(p/'failure.txt').read_text()[-1000:]
    (OUT/(name+'-review.json')).write_bytes(pack(evidence))
    print(state, list(evidence['rows']))
if __name__=='__main__':review(sys.argv[1])
