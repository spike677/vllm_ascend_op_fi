"""Attach P2 evidence to both matrices, keeping historical build identities separate."""
from pathlib import Path
from q4_preflight19 import read, sha, check, O
from q4_compare19 import pack
from service_trial21 import WHEEL
from source_review21 import group_identity, validate_routes

U=O/'service20'
H='## 当前准入制品 dev1505'
LABELS={'q4':'Qwen4','v41':'DeepSeek V4.1'}


def load(model):
    p=U/(model+'-dev5.json')
    if not p.exists():
        return None
    x=read(p)
    source=U/(x['window']+'-review.json')
    r=read(source)
    check(x['model']==model and x['build']==WHEEL==r['build']['sha256']
          and x['archive']==r['archive'] and x['scope']['group']==group_identity(r)
          and not any((x['qualification_granted'],x['field_elf'],x['a3_hardware'])), 'P2_SCOPE')
    seen=validate_routes(r,x['scope']['group'])
    expected={(item['public'],item['mode']) for item in r['validated'] if item['passed']}
    routes=[(k['public'],v) for k in x['records'] for v in k['routes']]
    check(len(set(routes))==len(routes)==x['passed_routes'] and set(routes)==expected
          and len(seen)==x['checked_routes'] and
          all(k['source_sha256']==sha(source.read_bytes()) for k in x['records']),'P2_EVIDENCE')
    return x


def lines(path):
    return [path.read_text(encoding='utf8').partition(H)[0].rstrip(),'',H,'']


def attach(model):
    x=load(model)
    if x is None:
        return
    src=U/(model+'-41.json')
    doc=read(src)
    md=src.with_suffix('.md')
    parts=lines(md)+[
        '下表对应[本次授权与恢复审计]('+model+'-dev5.json)和[命令回执]('+x['window']+'-review.json)。'
        '机理取同一目标和计算关系的专项证据。恢复、消费、输出变化取本轮新请求。表中未列的行本批未验证。','',
        '|库行|公开名|dcat|CFE|机理|新请求观察|恢复及审计|',
        '|---:|---|---|---|---|---|---|']
    assigned=set()
    for r in doc['rows']:
        r['admission21']=[]
        for v in r['product']:
            k,=[y for y in x['records'] if y['row']==r['row'] and y['public']==v['public']]
            check(k['public'] not in assigned and (not k['calculation_reuse'] or
                (k['mechanism_reference']==v['mechanism']['receipt_sha256'] and
                 k['mechanism']==v['mechanism']['level'])),'P2_DUPLICATE_OR_MECHANISM')
            assigned.add(k['public'])
            r['admission21'].append(k)
            obs=k['observations']
            ok=bool(obs and all(a['recovered'] and a['audit'] for a in obs))
            def route(name):
                return '通过' if name in k['routes'] else '单序列受限' if k['limit'] else '缺证'
            field='token_delta' if model=='v41' else 'text_delta'
            title='小样 token' if model=='v41' else '文本'
            effect='未测' if not obs else title+('有变化' if any(a[field] for a in obs) else '未见变化')
            restore='通过' if ok else '未测' if k['limit'] else '未证实'
            parts.append('|'+str(r['row'])+'|'+k['public']+'|'+route('dcat')+'|'+route('cfe')+
                         '|'+k['mechanism']+'|'+effect+'|'+restore+'|')
    check(len(assigned)==len(x['records'])==9,'P2_COUNT')
    doc['admission21']=dict(sha256=sha((U/(model+'-dev5.json')).read_bytes()),build=x['build'],
                        window=x['window'],group=x['scope']['group'],qualification_granted=False)
    src.write_bytes(pack(doc))
    md.write_bytes(('\n'.join(parts)+'\n').encode())


def index():
    from impact22 import checked
    records=[]
    for m in LABELS:
        x=load(m)
        if x is None:
            continue
        matrix=read(U/(m+'-41.json'))
        check(len(matrix['rows'])==41 and matrix['admission21']['sha256']==sha((U/(m+'-dev5.json')).read_bytes())
              and [v for r in matrix['rows'] for v in r['admission21']]==x['records'],'P2_JOIN')
        records.append(dict(model=m,work_review=checked(m),build=x['build'],window=x['window'],group=x['scope']['group'],
                rows={k:len({r['row'] for r in x['records'] if k in r['routes']}) for k in x['commands']},
                variants={k:len(v) for k,v in x['commands'].items()},limits=x['limits'],
                routes=[x['passed_routes'],x['checked_routes']],off_token_delta=x['drift'],
                recovered=sum(all(o['audit'] and o['recovered'] for o in r['observations'])
                              for r in x['records'] if r['observations']),
                linked=x['linked'],source=m+'-dev5.json',sha256=matrix['admission21']['sha256']))
    return records


def batch(result, parts):
    records=index()
    if not records:
        return
    result['admission21']=records
    parts.extend(['',H,'','前述 dev1503 数据保留作历史基线。'
            '本轮基于[独立安装的 dev1505](build-dev5.json)，逐变体复测服务入口和 CFE。'
            '复用只涉及[计算关系](dev5-difference.json)。带载测试和原生对照另见 [gates.json](gates.json)。','',
            '|模型|dcat 行 / 变体|CFE 行 / 变体|含重开的通过数 / 应查数|已关联专项|恢复变体|清理后 token 差异次数|',
            '|---|---|---|---|---|---|---|'])
    for x in records:
        counts=['%s / %s'%(x['rows'][k],x['variants'][k]) for k in ('dcat','cfe')]
        parts.append('|['+LABELS[x['model']]+']('+x['source']+')|'+'|'.join(counts+[
            ' / '.join(map(str,x['routes'])),str(len(x['linked'])),str(x['recovered']),str(x['off_token_delta'])])+'|')
    parts.extend(['','按实际部署分开计算。V4.1 单序列不能触发跨请求共享尺度。A3 与真实 ELF 均未登记。',''])


def gates(labels):
    from dispatch22 import checked as check_dispatch
    records=index()
    if not records:
        return []
    check_dispatch()
    check(read(U/'batch1.json')['admission21']==records, 'P2_BATCH')
    from gates_admission21 import comparison,evidence
    diff=comparison()
    (U/'dev5-difference.json').write_bytes(pack(diff))
    result=[]
    for idx in records:
        x=load(idx['model'])
        check(idx['work_review']['documented']==41 and idx['work_review']['qualification_granted'] is False,
              'MISSING_WORK_SCOPE')
        check(x==evidence(x['model'],x['window'],x['baseline'],x['load']),'P2_REPLAY')
        flags=[x['activation'] and x['reuse'],x['installation'],x['isolated_tests'],
               x['unique_catalogue'],x['contract'],True,x['native']]
        paths=['q4-41.json','v41-41.json','q4-41.md','v41-41.md','batch1.json','batch1.md',
               'source-review21.md','projection-review.tsv','projection-review.md','source-index21.json',
               'review-q4.md','review-v41.md','catalogue-dev5.json','cpu-dev5.json','cpu-dev5-groups.json',
               'install-dev5.json','build-dev5.json','dev5-difference.json','measurement-reuse.json',
               'native-dev5.md','tp8-q2-dev5.json','tp8-q3-dev5.json','tp8-v3-dev5.json',
               'qad1-review.json','impact22.tsv','dispatch22.md','dispatch22.json',idx['source'],x['window']+'-review.json']
        if idx['model']=='q4':
            paths+=['qread1-review.json','qsa-input21.md','qad2-paired.json','plainq3-review.json']
        for opt in (x['window']+'-control',x['baseline']+'-review',x['load'] and x['load']+'-review'):
            if opt and (U/(opt+'.json')).exists():
                paths.append(opt+'.json')
        sources={p:sha((U/p).read_bytes()) for p in paths}
        result.append(dict(**idx,gates=[dict(index=i,name=n,complete=bool(ok))
                         for i,(n,ok) in enumerate(zip(labels,flags,strict=True),1)],
                         control=x['control'],load=x['pressure'],complete=all(flags),scope='internal_batch_1',unified_candidate=False,evidence=sources,
                         qualification_granted=False,site_elf=False,a3_hardware=False))
    return result
