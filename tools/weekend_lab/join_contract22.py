"""Attach validated routes by deployment. Preserve earlier grades and raw windows."""
from collections import Counter

from q4_preflight19 import check, read, sha
from q4_compare19 import pack
from service_accept20 import ROOT, ROWS, SHARED, receipt
from service_trial21 import CONTRACT_WHEEL
from source_review21 import group_identity, validate_routes

HEADER='## dev1507 实际部署与入口'
VERSION='dev7'


def digest(name):
    return sha((ROOT/name).read_bytes())


def routes_by_variant(model, source, record):
    window=record['window']
    run=receipt(window)
    group=group_identity(run)
    check(record['model']==model and group==record['scope']['group']
          and record['build']==run['build']['sha256']==CONTRACT_WHEEL
          and record['archive']==run['archive'] and run['guard_ended'] and run['release']['removed']
          and not any(record[k] for k in ('a3_hardware','field_elf','qualification_granted')),
          'CONTRACT_DEPLOYMENT')
    check(all(p['profile'].split('-')[0]==model for p in run['profiles']),'PROFILE_MODEL')
    capacity=run['profiles'][0]['capacity']
    seen=validate_routes(run,group)
    limit=record['limits']
    check(run['closed']==limit and set(limit)==({SHARED} if capacity==1 else set()),'CAPACITY_SCOPE')
    names=read(ROOT/f'catalogue-{VERSION}.json')['public']
    entries={name:s['semantic'] for name,s in names.items() if 'semantic' in s}
    check(Counter(s['row'] for s in entries.values())==ROWS and len(record['records'])==len(entries)
          and {r['public'] for r in record['records']}==set(entries),'MODE_COUNT')
    observed={(s['public'],s['mode']):s for s in run['validated']}
    expected={(name,verb) for name in entries if name not in limit for verb in ('dcat','cfe')}
    expected.add(('quant.scale_overestimate','reopen'))
    check(seen==expected and record['checked_routes']==len(expected),'DEPLOYMENT_COVERAGE')
    items=[]
    for item in record['records']:
        public=item['public']
        check(item['row']==entries[public]['row'] and item['model']==model and
              item['window']==window and not item['qualification_granted'] and
              item['source_sha256']==digest(window+'-review.json'),'ITEM_MISMATCH')
        proof=item['observations']
        check(len({o['route'] for o in proof})==len(proof) and
              {o['route'] for o in proof}=={v for n,v in expected if public==n} and
              sorted(o['route'] for o in proof if o['accepted'])==item['routes'],'VARIANT_COVERAGE')
        for o in proof:
            r=observed[public,o['route']]
            check(r['row']==item['row'] and r['consumer']==o['consumer']==entries[public]['consumer']
                  and r['site']==o['site'] and not r['measured_native'] and not r['real_elf']
                  and o['recovered']==r['recovered'] and o['audit']==r['audit']
                  and o['accepted']==r['passed'],'ROUTE_RECEIPT')
        items.append(dict(model=model,row=item['row'],public=public,window=window,
                    deployment=group['deployment_sha256'],capacity=capacity,source=source,
                    site=proof[0]['site'] if proof else None,
                    consumer=proof[0]['consumer'] if proof else None,
                    routes=item['routes'],limited=public in limit,
                    mechanism=item['mechanism'],reference=item['mechanism_reference'],
                    recovered=bool(proof) and all(o['recovered'] and o['audit'] for o in proof),
                    text_changed=any(o['text_delta'] for o in proof) if proof else None,
                    token_changed=any(o['token_delta'] for o in proof) if proof else None,
                    drift=sum(o['off_token_delta'] for o in proof),qualification_granted=False))
    for mode in ('dcat','cfe','reopen'):
        check(record['commands'][mode]==[v['public'] for v in items if mode in v['routes']],'COMMANDS')
    check(sum(len(v['routes']) for v in items)==record['passed_routes'] and
          sum(v['drift'] for v in items)==record['drift'],'OPERATIONS')
    return items


def summary(model,source):
    record=read(ROOT/source)
    items=routes_by_variant(model,source,record)
    active=[v for v in items if not v['limited']]
    group=record['scope']['group']
    return dict(model=model,source=source,source_sha256=digest(source),window=record['window'],
                build=record['build'],capacity=items[0]['capacity'],deployment=group['deployment_sha256'],
                rows={mode:len({v['row'] for v in active if mode in v['routes']}) for mode in record['commands']},
                variants={k:len(v) for k,v in record['commands'].items()},
                routes=[record['passed_routes'],record['checked_routes']],recovered=sum(i['recovered'] for i in active),
                mechanism_counts=dict(Counter(v['mechanism'] for v in active)),
                text_change_rows=sorted({v['row'] for v in active if v['text_changed']}),
                token_change_rows=sorted({v['row'] for v in active if v['token_changed']}),
                off_token_delta=record['drift'],limits=record['limits'],qualification_granted=False),items


def deployments(model):
    for stem in (model,model+'-multi'):
        file=f'{stem}-{VERSION}.json' if stem==model else f'{stem}-{VERSION}-reviewed.json'
        if (ROOT/file).exists():
            yield summary(model,file)


def attach(model):
    rows=list(deployments(model))
    if not rows:
        return
    path=ROOT/(model+'-41.json')
    matrix=read(path)
    check([r['row'] for r in matrix['rows']]==list(range(1,42)),'MATRIX_ROWS')
    matrix['contract22']=[x for x,_ in rows]
    check(len(rows)==len({x['deployment'] for x,_ in rows}),'DUPLICATE_PROFILE')
    for row in matrix['rows']:
        row['contract22']=[v for _,items in rows for v in items if v['row']==row['row']]
    md=path.with_suffix('.md')
    parts=[md.read_text(encoding='utf8').partition(HEADER)[0].rstrip(),'',HEADER,'',
           '本节按[制品目录](catalogue-dev7.json)的实际部署单列。前面的 dev1505 表和工作状态保留当时的判定。'
           '同一行在多种容量下通过只计一个库行。重开单列在 JSON 中。'
           '实机使用蓝区 dcat 与 CFE 调用的 registry，尚无现场 ELF 结论。','',
           '|行|变体|部署容量|dcat|CFE|消费者|机理|注入期间变化|恢复与审计|',
           '|---:|---|---:|---|---|---|---|---|---|']
    for row in matrix['rows']:
        for item in row['contract22']:
            def status(label):
                return '通过' if label in item['routes'] else '容量受限' if item['limited'] else '待复查'
            effect='未执行' if item['limited'] else ('文本变化' if model=='q4' else 'token 变化') if (
                item['text_changed'] if model=='q4' else item['token_changed']) else '未观察到'
            parts.append('|'+str(item['row'])+'|['+item['public']+']('+item['source']+')|'+
                         '|'.join([str(item['capacity']),status('dcat'),status('cfe'),item['consumer'] or '—',
                                   item['mechanism'] if not item['limited'] else '未测', effect,
                                   '通过' if item['recovered'] else '未证'])+'|')
    path.write_bytes(pack(matrix))
    md.write_bytes(('\n'.join(parts)+'\n').encode())


def index():
    results=[]
    for model in ('q4','v41'):
        data=read(ROOT/(model+'-41.json'))
        check([r['row'] for r in data['rows']]==list(range(1,42)),'INCOMPLETE_MATRIX')
        actual=list(deployments(model))
        check([s for s,_ in actual]==data.get('contract22',[]),'INDEX_VERSION')
        for row in data['rows']:
            check(row.get('contract22',[])==[v for _,items in actual for v in items if v['row']==row['row']],
                  'MATRIX_RECORD')
        results.extend(s for s,_ in actual)
    return results


def batch(report,parts):
    rows=index()
    if not rows:
        return
    report['contract22']=rows
    parts.extend(['',HEADER,'','本节只引用[本次制品](build-dev7.json)。各部署独立核对，跨容量不累加。'
                  '门槛证据见 [gates.json](gates.json)，现场及发布状态另列。','',
                  '|蓝区部署|容量|dcat 行 / 变体|CFE 行 / 变体|含重开检查|恢复变体|清理后 token 差异|',
                  '|---|---:|---|---|---|---|---|'])
    for d in rows:
        label='Qwen4 真实权重 TP2' if d['model']=='q4' else 'V4.1 量化小样 TP2/EP2'
        counts=[str(d['rows'][k])+' / '+str(d['variants'][k]) for k in ('dcat','cfe')]
        parts.append('|['+label+']('+d['source']+')|'+str(d['capacity'])+'|'+
                     '|'.join(counts+[' / '.join(map(str,d['routes'])),str(d['recovered']),
                                    str(d['off_token_delta'])])+'|')
    parts.append('')

def gates(labels):
    rows=index()
    if not rows:
        return []
    from gates_admission21 import evidence
    check(read(ROOT/'batch1.json')['contract22']==rows,'STALE_BATCH')
    results=[]
    for item in rows:
        x=read(ROOT/item['source'])
        files=set([item['source'],'q4-41.json','v41-41.json','q4-41.md','v41-41.md','batch1.json','batch1.md',
               'projection-review.tsv','projection-review.md','source-review21.md','source-index21.json',
               'review-q4.md','review-v41.md','role-review22.md','dispatch22.json','dispatch22.md',
               'catalogue-dev7.json','build-dev7.json','native-dev7.md','cpu-dev7.json','cpu-dev7-groups.json',
               'dev7-difference.json','install-dev7.json',x['window']+'-review.json',x['window']+'-control.json',
               x['baseline']+'-review.json',*('tp8-'+t+'-dev7.json' for t in ('q2','q3','v2','v3'))])
        if item['model']=='v41' and item['capacity']>1:
            from multi_review22 import checked_measurements
            files.update(checked_measurements(x))
        else:
            check(x==evidence(x['model'],x['window'],x['baseline'],x['load'],wheel=CONTRACT_WHEEL),
                  'ARTIFACT_REPLAY')
        if x['model']=='q4':
            from control_review22 import review
            reviewed=review(x['window'],x['baseline'],'plainq3','plainq4')
            path=x['window']+'-outputs.json'
            check(pack(reviewed)==(ROOT/path).read_bytes(),'COMPARISON')
            files.update([path,'sequence22.json','sequence22.md','plainq4-review.json','plainq3-review.json',
                          'qread3-review.json',x['window']+'-readers.json','qsa-input21.md'])
        if x['load']:
            files.add(x['load']+'-review.json')
        flags=[x['activation'] and (x['reuse'] or x.get('measured',False)),x['installation'],x['isolated_tests'],
               x['unique_catalogue'],x['contract'],True,x['native']]
        results.append(dict(**item,scope='internal_batch_1',unified_candidate=False,
                    evidence={p:digest(p) for p in sorted(files)},complete=all(flags),
                    gates=[dict(index=i,name=label,complete=bool(ok))
                           for i,(label,ok) in enumerate(zip(labels,flags,strict=True),1)],
                    control=x['control'],load=x['pressure'],site_elf=False,a3_hardware=False))
    return results
