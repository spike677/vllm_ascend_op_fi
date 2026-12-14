"""Classify evidence at the granularity of an actual archived attempt."""
from collections import defaultdict
import re

def valid(t,name):
    if not t.get('passed') or t.get('missing') or t.get('audit_only'):return False
    receipts=t.get('dcat_receipts',{})
    if set(receipts)!={'inject','query','clean'}:return False
    if not all(re.fullmatch('[a-f0-9]{64}',x or '') for x in [*receipts.values(),t.get('evidence')]):return False
    workers=t['workers']
    if sorted(w['rank'] for w in workers)!=[0,1]:return False
    owners=0
    for w in workers:
        if not (w['restored'] and w.get('opened') and not w['failed'] and w['name']==name
                and w['site']==t['site'] and w['reads']==w['writes']):return False
        if w.get('non_owner'):
            if name!='b3.row12.vocabulary_collapse' or w['writes'] or w['changed'] or w['vocab_start']<=12:return False
        elif w['writes']>0 and w['changed']>0:owners+=1
        else:return False
    return owners>0


def summarize(ledger):
    successes=defaultdict(set)
    failures=defaultdict(list)
    for r in ledger['records']:
        name=r['mechanism']
        key=r['slot'],name
        if r['stale'] or ledger['slots'].get(key[0])!=r['deployment_sha256']:continue
        for t in r['attempts']:
            if t.get('audit_only'):continue
            if valid(t,name) and r['verification']=='小样实测':
                successes[key].add(t['site'])
            else:
                failures[key].append(dict(window=t.get('window'),site=t['site'],evidence=t.get('evidence'),
                   phase='试注入或证据复核',reason=t.get('missing') or '缺写入、消费、恢复或入口证明'))
    return {k:len(v) for k,v in successes.items()},failures


def incidents(ledger):
    rows=[dict(model=f['model'],stage=f['stage'],reason=f['raw_text'],archive=f['window'],
            sha256=f['evidence_sha256']) for f in ledger['failures']]
    for r in ledger['records']:
        for t in r['attempts']:
            for w in t.get('workers',[]):
                if not w.get('analysis_code'):continue
                rows.append(dict(model=r['slot'],name=r['mechanism'],stale=r['stale'],rank=w['rank'],
                   stage=w['stage'],reason=w['raw_text'] or w['analysis_code'],archive=t.get('window'),
                   sha256=t['evidence']))
    for i,h in enumerate(['338ffbaff48de03b84e82b08007257b9576d04b8a0a85a2a66be7315047c797f',
                           '24c0d50032faa8845fc317fd837483e6fc90cb914ad7319b9717af5d42b69087'],1):
        rows.append(dict(model='q4',stage='观测前启动',reason='外部定向 SIGKILL，未判定适配结果',
                         archive='dcat-blue-1214-q4-survey-r'+str(i),sha256=h))
    return rows

def check_trial(row,name):
    import hashlib,json
    for key in ('input_sha256','manifest_sha256','identity'):
        assert re.fullmatch('[a-f0-9]{64}',row[key])
    build=dict(image=row['image'],files=row['build'],arguments=row['args'])
    digest=hashlib.sha256((json.dumps(build,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()).hexdigest()
    assert row['identity']==digest
    proof=row if name=='b3.row23.nonfinite_projection' else row['proofs'][name]
    assert proof['exact'] and proof['audit']=='idle'
    for phase in ('observe','inject'):
        ranks=proof.get('history',proof)[phase]
        assert sorted(r['rank'] for r in ranks)==[0,1]
        for r in ranks:
            assert r['restored'] and r['site']==proof['site'] and not r.get('error') and not r.get('failed')
            assert r['pid']==row['owner_pid'][str(r['rank'])] and r['ep']==r['tp']==[0,1]
            assert r['calls']==1 and len(r['consumers'])==1
            if phase=='observe':assert r['writes']==r['changed']==0
            else:
                assert r['writes']==r['reads']==1 and r['changed']>0
                if name=='b3.row23.nonfinite_projection':
                    assert r['written_inf'] and r['consumer_inf'] and r['name']==name
                else:
                    from review_more import MODES,INDEXER,validate_path
                    validate_path(r,r['mode'])
                    mode_map=INDEXER if '.indexer.wq_b.' in r['site'] else MODES
                    assert mode_map[r['mode']]==name and proof['base']==proof['after']
                    assert len(r['bytes_check'])=={2:1,21:2}.get(r['mode'],0)
                    assert all(b['bytes']>0 and b['before_sha256']==b['restored_sha256'] for b in r['bytes_check'])


def coverage(active,baseline,receipts,library):
    """Immutable snapshots retain evidence. Never grant one identity another's results."""
    deployments={}
    for ledger in (baseline,active):
        sites,_=summarize(ledger)
        for slot,identity in ledger['slots'].items():
            if not any(s==slot for s,k in sites):continue
            selected={k:n for (s,k),n in sites.items() if s==slot}
            key=slot+'@'+identity
            deployments[key]=dict(model=slot,identity=identity,sites=selected,
                                    source='dcat',qualification_granted=False)
    for origin,row in receipts:
        if not row.get('closed') or not row.get('accepted') or row.get('qualification_granted') is not False:continue
        model=row['model']
        assert model in ('v4','v41') and re.fullmatch('[0-9a-f]{64}',row['identity'])
        key=model+'@'+row['identity']
        item=deployments.setdefault(key,dict(model=model,identity=row['identity'],sites={},source='development',
                                            receipts=[],qualification_granted=False))
        item['receipts'].append(origin)
        for name in row['accepted']:
            check_trial(row,name)
            assert name in library
            item['sites'][name]=1
    union={}
    for target in deployments.values():
        model=target['model']
        target['rows']=sorted({library[k] for k in target['sites'] if k in library})
        for k,n in target['sites'].items():
            union[model,k]=max(n,union.get((model,k),0))
    return deployments,union
