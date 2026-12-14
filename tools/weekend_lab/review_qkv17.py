"""Independently verify both ranks, actual QMM, restoration and the baseline envelope."""
import json,math,sys
from v4_1214 import BASE,OUT,sha,pack
def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==h for f,h in sums.items())
    frozen=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(sums[f]==h for f,h in frozen['files'].items())
    st=read('state')
    assert st['closed']
    plan=read('qkv-site')
    out=dict(window=name,state=st,site=plan['site'],identity=plan['identity'],manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),rows={},qualification_granted=False)
    if 'failure.txt' in sums:out['failure']=(p/'failure.txt').read_text()
    def choice(tag):
        x,=read(tag)['choices']
        assert len(x['logprobs']['tokens'])==len(x['logprobs']['token_logprobs'])==4
        return x
    ids={}
    def ranks(tag):
        rows=sorted(read(tag),key=lambda r:r['rank'])
        assert [r['rank'] for r in rows]==[0,1]
        for r in rows:
            assert ids.setdefault(r['rank'],r['pid'])==r['pid'] and not r.get('error')
            if tag.endswith(('-before','-audit')):assert r['idle']
        return rows
    def delta(a,b):
        if a['logprobs']['tokens']!=b['logprobs']['tokens']:return None
        return max(abs(x-y) for x,y in zip(a['logprobs']['token_logprobs'],b['logprobs']['token_logprobs']))
    for i in plan['rows']:
        k=str(i)+'-'
        if k+'before.json' not in sums:continue
        ranks(k+'before')
        if k+'refusal.json' in sums:
            doc=read(k+'refusal')
            out['rows'][i]=dict(accepted=False,refusal=doc,description='拒绝，保留首个异常',gap='未取得完整消费证明',next='按拒绝记录核对入口')
            continue
        if k+'inject-comparison.json' not in sums:
            out['rows'][i]=dict(accepted=False,description='观测未完成或未到达读者',gap='未取得改写和消费证明',next='核对 DQ 来源及 QMM 实际签名')
            continue
        site=plan['site']
        assert all(w['site']==site and w['dtype']=='torch.int8' for w in ranks(k+'preflight'))
        details={}
        for phase in ('observe','inject'):
            label=k+phase
            arm=ranks(label+'-arm')
            close=ranks(label+'-close')
            ranks(label+'-audit')
            for w,a in zip(close,arm):
                assert w['site']==a['site']==site and w['owner']==a['owner']==name+'-'+label
                assert w['restored'] and w['mode']==i and w['calls']==len(w['steps'])
                if phase=='observe':assert not w['writes'] and not w['proof'] and not w['changed']
                else:
                    assert len(w['proof']) in {2:(1,),21:(1,2)}.get(i,(0,))
                    for h in w['proof']:assert h['before_sha256']==h['restored_sha256'] and h['bytes']>0
                    for s in w['steps']:
                        if 'before' in s:assert s['before']==s['restored']
            details[phase]=close
        plain=[choice('base'+str(j)) for j in range(3)]
        observed=choice(k+'observe')
        x=choice(k+'inject')
        health=choice(k+'inject-health')
        stable=all(t==plain[0] for t in plain)
        changed=all(x['text']!=t['text'] for t in plain+[observed])
        restored=all(health['text']==t['text'] for t in plain)
        exact=health==plain[0]
        good=all(w['reads']>0 and w['changed']>0 and w['writes']>0 and w['reads']==sum('output' in s for s in w['steps']) for w in details['inject'])
        readback=all(w['reads']>0 for w in details['observe'])
        if i==20:good=good and all(any('restored' in s for s in w['steps']) for w in details['inject'])
        if i in (2,21):good=good and all(w['calls']==w['reads'] and w['written'] for w in details['inject'])
        effect=changed or (stable and observed==plain[0] and x!=plain[0])
        accepted=good and readback and effect and restored and (not stable or exact)
        message=('真实写入、消费、撤销及空闲审计通过' if good and readback else '实际写入或消费未证实')
        message+='。文字'+('变化' if changed else '未证实变化')+'，清理后文字'+('恢复' if restored else '有差异')
        if not stable:message+='。基线概率波动'
        out['rows'][i]=dict(accepted=accepted,description=message,
          gap='' if accepted else '写入或消费不足' if not good else '效果或恢复未证实',
          next='核对 A3 实际部署路径' if accepted else '检查原始算子和对照输出',
          evidence=details,baseline_stable=stable,exact=exact,baseline=[r['text'] for r in plain],
          baseline_delta=[delta(plain[0],v) for v in plain],fault=x['text'],after=health['text'],
          fault_delta=delta(plain[0],x),health_delta=delta(plain[0],health),effect=effect)
    out['pids']=ids
    (OUT/(name+'-review.json')).write_bytes(pack(out))
    print(st,[(i,v['description']) for i,v in out['rows'].items()])
if __name__=='__main__':review(sys.argv[1])
