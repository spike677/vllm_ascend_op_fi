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
    if 'failure.txt' in sums:
        out['failure']=(p/'failure.txt').read_text()
        if 'startup17.jsonl' in sums:
            import datetime
            samples=[json.loads(line) for line in (p/'startup17.jsonl').read_bytes().splitlines()]
            deaths={}
            for sample in samples:
                for pid,(label,state,parent,rss,waitstatus) in sample['processes'].items():
                    if label.startswith('VLLM::Worker') and 0 < (waitstatus & 127) < 127:
                        deaths.setdefault(pid,dict(signal=waitstatus & 127,parent=parent,process_state=state,
                            time=datetime.datetime.fromtimestamp(sample['time'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
            if deaths:
                out['worker_exits']=dict(deaths=deaths,last_memory=samples[-1]['memory'],
                    status='before_warm' if 'warm.json' not in sums else 'after_warm',
                    source='unknown',startup_log_sha256=sums['startup17.jsonl'])
    trace=OUT/(name+'-signals.json')
    if trace.exists():
        record=json.loads(trace.read_bytes())
        assert record['removed'] is True and record['name']==name
        assert len(set(record['workers']))==2 and record['started']<record['ended']
        assert all(e['target'] in record['workers'] and e['signal']==9 for e in record['signals'])
        if record['signals']:
            if 'worker_exits' in out:
                out['worker_exits']['source']='targeted signal_generate trace'
        out['host_signal_evidence']=dict(file=trace.name,sha256=sha(trace.read_bytes()),
            targets=sorted(set(e['target'] for e in record['signals'])),removed=record['removed'])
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
        if any(w.get('error') for w in read(k+'before')):
            prior=read(k+'before')
            first=next(w['error'] for w in prior if w.get('error'))
            ep=rev=='qkv-r1' and 'get_ep_group' in first
            out['rows'][i]=dict(accepted=False,refusal=prior,description='初始审计失败，未改写',
                gap='未启用 EP 时错误核对了底层 EP 通信组' if ep else first.strip().splitlines()[-1],
                next='按启动配置核对 TP 组、rank 和 EP 开关' if ep else '核对首个审计异常及实际身份')
            continue
        ranks(k+'before')
        if k+'refusal.json' in sums:
            doc=read(k+'refusal')
            errors=[w['error'].strip().splitlines()[-1] for w in doc['details'] if w.get('error')]
            assert errors
            pre=doc.get('state_unchanged') is True
            if pre:
                assert sorted(w['rank'] for w in doc['details'])==[0,1] and all(w.get('idle') for w in doc['details'])
            else:
                ranks(k+doc['phase']+'-audit')
            out['rows'][i]=dict(accepted=False,refusal=doc,description='预检拒绝，未写入' if pre else '安装拒绝，已审计',
                gap=errors[0],next='改用 named_parameters 保留重复别名检查' if 'remove_duplicate' in errors[0] else '按拒绝记录核对入口')
            continue
        if k+'inject-comparison.json' not in sums:
            last={t:read(k+t) for t in ('observe-close','observe-audit','inject-close','inject-audit') if k+t+'.json' in sums}
            out['rows'][i]=dict(accepted=False,description='观测未完成或未到达读者',evidence=last,gap='未取得完整改写和消费证明',
                next='核对 DQ 来源及 QMM 实际签名' if i in (2,21,9,11,20,31,37) else '核对该层写入与实际消费路径')
            continue
        checks=ranks(k+'preflight')
        site=checks[0]['site']
        assert all(w['site']==site and w['dtype']=='torch.int8' for w in checks)
        if i in (2,21,9,11,20,31,37):assert site==plan['site']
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
                    if w.get('non_owner'):
                        assert i==12 and not w['writes'] and not w['reads'] and not w['proof']
                    else:
                        assert len(w['proof']) in {2:(1,),12:(1,),21:(1,2)}.get(i,(0,))
                    for h in w['proof']:assert h['before_sha256']==h['restored_sha256'] and h['bytes']>0
                    for s in w['steps']:
                        if i==20 and 'before' in s:assert s['before']==s['restored']
            details[phase]=close
        plain=[choice(('long-base' if i==6 else 'base')+str(j)) for j in range(3)]
        observed=choice(k+'observe')
        x=choice(k+'inject')
        health=choice(k+'inject-health')
        stable=all(t==plain[0] for t in plain)
        changed=all(x['text']!=t['text'] for t in plain+[observed])
        restored=all(health['text']==t['text'] and health['logprobs']['tokens']==t['logprobs']['tokens'] for t in plain+[observed,choice(k+'observe-health')])
        exact=health==plain[0]
        active=[w for w in details['inject'] if not w.get('non_owner')]
        assert len(active)==(1 if i==12 else 2)
        good=all(w['reads']>0 and w['changed']>0 and w['writes']>0 and w['reads']==sum('output' in s for s in w['steps']) for w in active)
        readback=all(w['reads']>0 or (i==12 and w.get('non_owner')) for w in details['observe'])
        if i==12:
            token=plain[0]['token_ids'][0]
            for w in details['inject']:
                a,b=w['vocab']
                assert w['token']==token and (a<=token<b)==(not w.get('non_owner'))
            assert all(s['logit']==0 for s in active[0]['steps'])
        if i in (6,22):
            for w in active:
                for s in w['steps']:
                    if i==6:
                        assert s['source']==[4095,0,1] and s['table'][0]==s['before'][0]
                        assert all(s['table'][j]!=s['before'][j] for j in (1,2))
                    else:assert s['source']==[s['length']-2] and s['table']!=s['before']
        if i in (15,26):
            for normal,fault in zip(details['observe'],details['inject']):
                a,=normal['steps']
                b,=fault['steps']
                if i==15:
                    assert a['input']==a['writer']==a['owner_after_writer']!=a['ready']
                    assert b['input']==b['ready']==b['owner_after_writer']!=b['writer']
                    assert b['storage']>b['view_bytes'] and b['next_state']!=b['input']
                else:
                    assert a['before']==a['restored'] and b['before']==b['restored']
                    assert b['source']==b['destination'] and b['total']>=b['width']==2048 and b['rows']>1
        if i==13:
            for normal,fault in zip(details['observe'],details['inject']):
                a,=normal['steps']
                b,=fault['steps']
                assert a['input']==a['modified'] and b['input']!=b['modified']
                assert a['reader']==b['reader']=='AscendFusedMoEMethod.apply'
                good=good and a['input']==b['input'] and a['ids']!=b['ids'] and a['output']!=b['output']
        if i in (14,40,41):
            for phase,proofs in details.items():
                for w in proofs:
                    assert not w.get('pending') and not w.get('rejected') and len(w['steps'])==1
                    s=w['steps'][0]
                    assert set(s['positions'])<=set(s['selected'])
                    assert s['restored']==s['before'] and len(s['before'])==4
                    assert s['mapping']==(s['slots'][::-1] if i==40 and phase=='inject' else s['slots'])
                    if phase=='observe':assert s['before']==s['written']
                    elif i==40:assert s['written']==[s['before'][k] for k in (1,0,3,2)]
                    else:
                        assert all(t==u for j,(t,u) in enumerate(zip(s['before'],s['written'])) if j!=(1 if i==14 else 3))
        if i in (19,39):
            good=good and all(any(t['reader']=='tp.all_gather' and t['original']!=t['output']
                  and t['contracted_k']==(2048 if i==19 else 32) for t in w['steps']) for w in active)
        if i==20:good=good and all(any('restored' in s for s in w['steps']) for w in details['inject'])
        if i in (2,21):good=good and all(w['calls']==w['reads'] and w['written'] for w in details['inject'])
        effect=changed or (stable and observed==plain[0] and x['logprobs']!=plain[0]['logprobs'])
        local_route_effect=i==13 and good and readback
        accepted=good and readback and (effect or local_route_effect) and restored and (not stable or exact)
        message=('真实写入、消费、撤销及空闲审计通过' if good and readback else '实际写入或消费未证实')
        message+='。文字'+('变化' if changed else '未证实变化')+'，清理后文字'+('恢复' if restored else '有差异')
        if local_route_effect:message+='。原始路由分数逐位相同，量化后专家 ID 与真实 MoE 输出变化'
        if not stable:message+='。基线概率波动'
        out['rows'][i]=dict(accepted=accepted,site=site,description=message,
          gap='' if accepted else '写入或消费不足' if not good else '效果或恢复未证实',
          next='核对 A3 实际部署路径' if accepted else '检查原始算子和对照输出',
          evidence=details,baseline_stable=stable,exact=exact,baseline=[r['text'] for r in plain],
          baseline_delta=[delta(plain[0],v) for v in plain],fault=x['text'],after=health['text'],
          fault_delta=delta(plain[0],x),health_delta=delta(plain[0],health),effect=effect,local_route_effect=local_route_effect)
    out['pids']=ids
    (OUT/(name+'-review.json')).write_bytes(pack(out))
    print(st,[(i,v['description']) for i,v in out['rows'].items()])
if __name__=='__main__':review(sys.argv[1])
