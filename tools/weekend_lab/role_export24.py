"""Publish the reviewed criteria and the evidence for each deployment, without re-grading."""
import csv
from collections import defaultdict
from decimal import Decimal

from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from service_review20 import OUTPUT
from service_trial21 import ROLE_BUILDS

HEADER='## 当前判据和归一化与位置回执'


def table(name):
    with (OUTPUT/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def binding(review,proof):
    check(set(proof['routes'])>={'dcat','cfe'} and all(
        r['audit'] and r['recovery']=='state_verified'
        for r in [*proof['routes'].values(),proof['measurement']]),'ROUTE_PROOF')
    recipe=proof['recipe']
    check(int(review['row'])==recipe['row'] and review['version']==recipe['semantic_version']
          and Decimal(review['gain'])==Decimal(str(recipe['gain'])) and review['reader']==recipe['consumer'],
          'REVIEW_CONTRACT')
    check(review['grade'] in ('原机理一致','部分机理一致','效果代理','证据不足') and
          review['finding'] and review['counterexample'],'MANUAL_DECISION')
    return dict(**review,role=recipe['role'],site=recipe['scope'],adapter=recipe['adapter_version'],
                writes_and_consumption=True,routes=proof['routes'],
                measurement=proof['measurement'],comparison=proof.get('comparison'),
                historical_reproduction=False,
                field_validated=False,qualification_granted=False)


def reviewed_groups(model):
    groups=defaultdict(list)
    for review in table('role-decisions24.tsv'):
        check(review['model'] in ('q4','v41'),'REVIEW_MODEL')
        if review['model']==model:
            groups[review['formal']].append(review)
    for tag,records in groups.items():
        name=tag+'-join.json'
        doc=read(OUTPUT/name)
        scope=read(OUTPUT/(tag+'-scope.json'))
        observed=doc['variants']
        check(doc['formal']==tag and scope['profile']['model']==model and
              scope['group']['archive']==doc['formal_archive'] and
              doc['artifact']==scope['artifact'] in ROLE_BUILDS and not scope['measures_enabled'] and
              not doc['real_elf'] and not doc['qualification_granted'],'JOIN_IDENTITY')
        check(len(records)==len(observed) and {r['public'] for r in records}==observed.keys(),'HAND_REVIEW')
        results=[binding(r,observed[r['public']]) for r in records]
        deployment=scope['group']['deployment_sha256']
        yield dict(formal=tag,source=name,sha256=sha((OUTPUT/name).read_bytes()),artifact=doc['artifact'],
                   archive=doc['formal_archive'],measured=doc['measured'],
                   measurement_archive=doc['measurement_archive'],deployment=deployment,
                   configuration=scope['group']['deployment'],qualification_granted=False),results


def observed_routes(row):
    """Only join routes contained in the same signed-off input, never across deployments."""
    result=[]
    for item in row['contract22']:
        if item['limited'] or not {'cfe','dcat'}<=set(item['routes']):
            continue
        check(item['consumer'] and item['recovered'] and not item['qualification_granted'],
              'PROJECTION_CLOSURE')
        result.append((item['window'],item['public'],item['deployment'],item['mechanism'],item['text_changed']))
    for item in row['roles24']:
        routes=item['routes']
        check({'cfe','dcat'}<=routes.keys() and item['writes_and_consumption'] and item['reader'] and
              not item['qualification_granted'] and all(p['audit'] and p['recovery']=='state_verified'
                  for p in routes.values()),'ROLE_CLOSURE')
        result.append((item['formal'],item['public'],item['deployment'],item['grade'],
                       any(p['text_change'] for p in routes.values())))
    return [dict(window=w,public=p,deployment=d,mechanism=g,text_changed=t)
            for w,p,d,g,t in result]


def development(matrix):
    """The model union and historical work snapshot answer different questions."""
    active=[]
    names=set()
    changed=[]
    for row in matrix['rows']:
        proofs=observed_routes(row)
        if proofs:
            active.append(row['row'])
        names.update((row['row'],r['public']) for r in proofs)
        if any(p['text_changed'] for p in proofs):
            changed.append(row['row'])
        row['installed_closures']=proofs
    summary=dict(rows=active,variants=len(names),observed_changes=changed,
                 basis='same deployment dcat + CFE, real consumption, clean and audit',
                 scope='per-build observations',qualification_granted=False)
    matrix['installed_summary']=summary
    return summary


def attach(model):
    path=OUTPUT/(model+'-41.json')
    matrix=read(path)
    check([r['row'] for r in matrix['rows']]==list(range(1,42)),'ORDER')
    reviewed=table('active-criteria24.tsv')
    rules={int(x['row']):dict(status=x['status'],condition=x['condition']) for x in reviewed}
    check(len(rules)==len(reviewed) and set(rules)<=set(range(1,42)),'RULES')
    groups=list(reviewed_groups(model))
    matrix['criteria_source']=dict(legacy='criteria and requirement remain historical',
            current='active_rule, review21, work and deployment-specific contracts',
            references={name:sha((OUTPUT/name).read_bytes())
                        for name in ['active-criteria24.tsv','role-decisions24.tsv']})
    matrix['roles24']=[g for g,_ in groups]
    for row in matrix['rows']:
        n=row['row']
        row['active_rule']=rules.get(n,dict(status='按逐项审查',condition=row['work']['next']))
        row['roles24']=[dict(r,deployment=g['deployment'],source=g['source']) for g,entries in groups
                        for r in entries if int(r['row'])==n]
        check(len({(r['public'],r['deployment']) for r in row['roles24']})==len(row['roles24']),'DUPLICATE')
    recent=development(matrix)
    md=path.with_suffix('.md')
    body=md.read_text(encoding='utf8').partition(HEADER)[0].rstrip()
    lines=[body,'',HEADER,'',
           f"截至本次导出，按模型合并各部署已核实的安装后双入口记录，共 {len(recent['rows'])} 行、"
           f"{recent['variants']} 个公开变体。行号为 "+'、'.join(map(str,recent['rows']))+'。'
           '每个变体须在同一部署内完成 dcat 和 CFE、真实消费、恢复和审计。'
           'JSON 的 installed_closures 保留窗口和部署，work 仍指 dev1505。统一候选与现场验证另计。','',
           'JSON 中 criteria 和 requirement 保留历史描述。当前核对以原始资料、review21、work 和实测变体契约为准。'
           '下表列出[判据修订](active-criteria24.tsv)。其余各行仍须查对应的逐项审查。','',
           '|库行|口径|当前核对条件|','|---:|---|---|']
    for n,r in rules.items():
        lines.append(f"|{n}|{r['status']}|{r['condition']}|")
    if groups:
        lines.extend(['','**归一化与位置**　[逐变体机理与反例](role-decisions24.tsv)按实际制品和读者核对。'
                      '注入期间的变化取正式入口末批相对基线的观察，存在独立的正常波动。'
                      '状态恢复包括全组清理、缓存处理、新请求和空闲审计。现场 ELF、A3 与统一候选均未认定。','',
                      '|行|部署与变体|dcat / CFE|机理|业务效果|清理后 token 差异次数|恢复|读者|',
                      '|---:|---|---|---|---|---:|---|---|'])
    for row in matrix['rows']:
        for r in row['roles24']:
            routes=list(r['routes'].values())
            effect='文本变化' if any(s['text_change'] for s in routes) else (
                'token 变化' if any(s['token_change'] for s in routes) else '未见变化')
            lines.append(f"|{r['row']}|[{r['formal']} · {r['public']}]({r['source']})|通过 / 通过|"
                         f"{r['grade']}|{effect}|{sum(bool(s['off_change']) for s in routes)} / {len(routes)}|"
                         f"状态通过|{r['reader']}|")
    path.write_bytes(pack(matrix))
    md.write_bytes(('\n'.join(lines)+'\n').encode())
