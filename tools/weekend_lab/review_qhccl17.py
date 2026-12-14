"""Verify private buffer, original symbol journal, both ranks, and independent byte oracle."""
from v4_1214 import BASE,OUT,sha,pack,json,sys
from axes17 import axes
from qhccl_pre17 import config
from math import prod

def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==h for f,h in sums.items())
    frozen=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(sums[f]==h for f,h in frozen['files'].items())
    st=read('state')
    assert st['closed'] and read('abi')==config() and read('qkv-site')['rows']==[38]
    evidence=dict(window=name,state=st,abi=read('abi'),manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),
                  rows={},qualification_granted=False)
    def save():
        (OUT/(name+'-review.json')).write_bytes(pack(evidence))
        print(st,evidence['rows'].get(38,{}).get('axes','NO_NATIVE_PROOF'))
    if 'failure.txt' in sums:evidence['failure']=(p/'failure.txt').read_text()[-1000:]
    if '38-inject-comparison.json' not in sums:
        for k in ['38-refusal','38-observe-close','38-inject-close']:
            if k+'.json' in sums:evidence[k]=read(k)
        return save()
    pids={}
    def ranks(k):
        rows=sorted(read('38-'+k),key=lambda w:w['rank'])
        assert [w['rank'] for w in rows]==[0,1]
        for w in rows:
            assert pids.setdefault(w['rank'],w['pid'])==w['pid'] and w['native_idle'] and not w.get('error')
            assert w['tp']==[0,1] and not w['ep_enabled']
        return rows
    assert all(w['idle'] for w in ranks('before'))
    site='@tp.all_reduce/HcclAllReduce'
    assert all(w['site']==site for w in ranks('preflight'))
    for phase in ['observe','inject']:
        live=phase=='inject'
        end=ranks(phase+'-close')
        evidence[phase]=end
        assert all(w['idle'] for w in ranks(phase+'-audit'))
        shapes=[]
        for w,a in zip(end,ranks(phase+'-arm')):
            assert w['site']==a['site']==site and w['owner']==a['owner']==name+'-38-'+phase
            assert w['restored'] and not w.get('pending') and not w.get('rejected')
            assert w['reads']==w['calls']==1 and w['writes']==int(live)
            s,=w['steps']
            assert s['caller_preserved'] and 0<prod(s['shape'])<=32*1024*1024
            shapes.append(s['shape'])
            raw=(p/('hccl-%s.jsonl'%w['pid'])).read_bytes().splitlines(keepends=True)
            m=[line for line in raw if json.loads(line)['order']==s['log'][0]['order']]
            assert sha(b''.join(m))==s['log_sha256'] and [json.loads(t) for t in m]==s['log']
            assert [r['phase'] for r in s['log']]==(['quantized_before_real_hccl','entry','real_completed'] if live else ['entry'])
            for r in s['log']:
                assert r['symbol']=='HcclAllReduce' and r['result']==0 and r['state']==2*int(live)
                assert r['send']==s['send'] and r['count']==prod(s['shape']) and r['pid']==w['pid']
            if live:
                assert s['quantized']==s['reference']!=s['before']
                assert s['changed']==w['changed']>0 and s['scale']==s['expected_scale']>0
            else:assert not w['changed']
        assert shapes[0]==shapes[1] and end[0]['steps'][0]['output']==end[1]['steps'][0]['output']
    def reply(tag):
        x,=read(tag)['choices']
        assert len(x['token_ids'])==4
        return x
    controls=[reply(k) for k in ['base0','base1','base2','38-observe','38-observe-health']]
    fault,off=map(reply,['38-inject','38-inject-health'])
    changed=all(fault['token_ids']!=x['token_ids'] for x in controls)
    restored=all(off['token_ids']==x['token_ids'] for x in controls)
    exact=all(off['logprobs']==x['logprobs'] for x in controls)
    evidence['rows'][38]=dict(site=site,accepted=restored,method='Native INT8',
        description='HcclAllReduce 私有发送缓冲与 INT8 参考逐位一致，真实通信完成',
        gap='' if restored else '新请求输出需复核',next='黄区实际组和库身份核验',
        baseline=[x['token_ids'] for x in controls],fault=fault['token_ids'],off=off['token_ids'],
        axes=axes('双 rank 写入、消费通过','原生 HCCL，absMax/127 量化与反量化',
          'token '+('变化' if changed else '未证实变化'),
          '撤销及缓冲归零，'+('token 一致' if restored else 'token 有差异')+('，概率一致' if exact else '，概率有差异'),
          True,changed,restored))
    save()
if __name__=='__main__':review(sys.argv[1])
