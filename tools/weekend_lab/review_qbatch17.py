"""Verify the B8 API envelope and observed sub-batches separately."""
import json,math,re,sys
from v4_1214 import BASE,OUT,sha,pack

def choices(r):
    items=sorted(r['choices'],key=lambda x:x['index'])
    assert [x['index'] for x in items]==list(range(8))
    assert all(len(x['token_ids'])==len(x['logprobs']['token_logprobs'])==4 for x in items)
    return items

def join(frame,rid):
    result=[]
    cursor=0
    ids=frame['ids']
    assert 2<=len(ids)<=8 and len(set(ids))==len(ids)
    for key in ids:
        a,b=frame['ranges'][key]
        assert a==cursor and b>a
        cursor=b
        match=re.fullmatch(re.escape(rid)+r'-([0-7])(?:-[0-9a-f]+)?',key)
        if not match:raise ValueError('NO_RESPONSE_INDEX_JOIN')
        result.append(int(match[1]))
    assert cursor==frame['count'] and len(set(result))==len(ids)
    return result

def review(rev):
    name='dcat-blue-1214-q4-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    checks=read('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==v for k,v in checks.items())
    plan=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(checks[k]==v for k,v in plan['files'].items())
    assert read('state')['closed'] and read('qkv-site')['rows']==[10]
    expected=read('qkv-site')['site']
    evidence=dict(window=name,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),state=read('state'),qualification_granted=False)
    result=dict(accepted=False,site=expected,description='未获完整 B8 实测',gap='未取得双 rank 调度及读取证据',next='核查实际调度、逐请求范围和消费')
    def save():
        evidence['rows']={10:result}
        (OUT/(name+'-review.json')).write_bytes(pack(evidence))
        print(evidence['state'],result['description'],result['gap'])
    if evidence['state']['phase']=='PORT_PREFLIGHT_FAILED':
        assert evidence['state']['server_started'] is False
        assert checks['failure.txt']==checks['controller.log'] and not any(k.startswith('10-') for k in checks)
        assert 'Address already in use' in (p/'controller.log').read_text()
        result.update(description='端口占用，启动前终止',gap='没有执行注入',next='单独端口复测')
    if '10-inject-comparison.json' not in checks:
        if 'failure.txt' in checks:evidence['failure']=(p/'failure.txt').read_text()[-1200:]
        for k in ('10-refusal','10-observe-close','10-inject-close'):
            if k+'.json' in checks:evidence[k]=read(k)
        return save()
    ids={}
    def ranks(label):
        a=sorted(read('10-'+label),key=lambda w:w['rank'])
        assert [w['rank'] for w in a]==[0,1]
        for w in a:
            assert ids.setdefault(w['rank'],w['pid'])==w['pid'] and not w.get('error')
            assert w['tp']==[0,1] and not w['ep_enabled']
        return a
    assert all(w['idle'] for w in ranks('before'))
    assert all(w['site']==expected and w['dtype']=='torch.int8' for w in ranks('preflight'))
    touched=set()
    for phase in ('observe','inject'):
        rid=read('10-'+phase)['id']
        arm=ranks(phase+'-arm')
        end=ranks(phase+'-close')
        evidence[phase]=end
        assert all(w['idle'] for w in ranks(phase+'-audit'))
        assert end[0]['frames']==end[1]['frames']
        assert [s['frame'] for s in end[0]['steps']]==[s['frame'] for s in end[1]['steps']]
        for a,w in zip(arm,end):
            assert a['owner']==w['owner']==name+'-10-'+phase and w['restored'] and w['site']==expected
            assert w['calls']==w['reads']==len(w['steps']) and w['reads']>0
            for s in w['steps']:
                frame=s['frame']
                assert any(t['joined']==frame and t['scheduled']=={k:b-a for k,(a,b) in frame['ranges'].items()} for t in w['frames'])
                try:indices=join(frame,rid)
                except ValueError as exc:
                    result['gap']=str(exc)
                    return save()
                assert len(s['output'])==len(indices)
                if phase=='observe':
                    assert not w['writes'] and not w['changed'] and s['scale_before']==s['scale_used'] and s['q_before']==s['q_used']
                    continue
                assert w['writes']==w['reads'] and w['changed'] and s['scale_before']!=s['scale_used']
                parts=s['per_request']
                assert {t['id'] for t in parts}==set(frame['ids'])
                assert math.isclose(s['scale'],max(t['max_abs'] for t in parts)/7,rel_tol=1e-5)
                assert all(t['shared_scale_changed'] and t['delta'] for t in parts)
                touched.update(indices)
    control=[choices(read(k)) for k in ['base0','base1','base2','10-observe','10-observe-health']]
    injected=choices(read('10-inject'))
    off=choices(read('10-inject-health'))
    details=[]
    for i in range(8):
        base=[r[i]['token_ids'] for r in control]
        details.append(dict(index=i,hit=i in touched,baseline=base,fault=injected[i]['token_ids'],health=off[i]['token_ids'],
            changed=all(injected[i]['token_ids']!=t for t in base),restored=all(off[i]['token_ids']==t for t in base),
            exact=all(off[i]['logprobs']==t[i]['logprobs'] for t in control)))
    effect=[d['index'] for d in details if d['changed'] and d['hit']]
    recovered=all(d['restored'] for d in details)
    from axes17 import axes
    covered=touched==set(range(8))
    accepted=covered and recovered
    result['axes']=axes('双 rank 写入、消费通过' if covered else '仅部分请求触发',
        '已核对实际子批、共用尺度及逐请求量化偏差',
        '回答变化索引 '+str(effect) if effect else '回答变化未证实',
        '撤销、审计通过，'+('八题 token 恢复' if recovered else '八题 token 恢复未证实')+
        ('，概率一致' if all(x['exact'] for x in details) else '，概率有差异'),covered,bool(effect),recovered)
    result.update(accepted=accepted,choices=details,description=f'同批读到 {len(touched)}/8，回答变化 {effect}，八题 token 恢复 {recovered}',
        gap='' if accepted else '八题合批覆盖或恢复未证实',
        next='核对 A3 实际部署路径' if accepted else result['next'])
    save()
if __name__=='__main__':review(sys.argv[1])
