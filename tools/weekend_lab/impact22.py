"""Join hand-reviewed follow-up work to verified routes. No new qualifications."""
from collections import Counter
import csv

from q4_preflight19 import check, read, sha, O
from q4_compare19 import pack


U=O/'service20'
INDEX=U/'impact22.tsv'
STATES={'开发未完成','配置核对','明确不适用','蓝区已验','复用第15行','按决定不支持',
        '需目标硬件','需完整模型','需闭源适配'}


def decisions():
    with INDEX.open(encoding='utf8',newline='') as f:
        items=list(csv.DictReader(f,delimiter='\t'))
    check([int(r['row']) for r in items]==list(range(1,42)),'DECISION_ROWS')
    for item in items:
        for m in ('q4','v41'):
            check(item[m+'_state'] in STATES and item[m+'_next'].strip(),'DECISION_INCOMPLETE')
    return items


def reviewed_operational(r, side, model):
    check(r['row']==int(side['row']) and r['review21']['source'] and not
          (r['qualification_granted'] or r['review21']['field_confirmed']),'REVIEW_KEY')
    status=side[model+'_state']
    variants=r.get('admission21',[])
    passed=[]
    check(len({v['public'] for v in variants})==len(variants), 'DUPLICATE_VARIANT')
    for item in variants:
        observations=item['observations']
        actual=[o['route'] for o in observations]
        check(len(actual)==len(set(actual)) and sorted(actual)==sorted(item['routes']), 'ROUTE_MISMATCH')
        if set(actual)>={'dcat','cfe'} and all(x['accepted'] and x['consumer'] and x['recovered']
                                               and x['audit'] for x in observations):
            passed.append(item['public'])
    if status=='蓝区已验':
        check(variants and len(variants)==len(passed) and
              all(k['calculation_reuse'] for k in variants),'UNSUPPORTED_READY')
    first=[]
    if variants:
        if model=='q4':
            first.append('qad1-review.json')
        if any(v['public']=='projection.input_buffer_swap' for v in variants) and model=='q4':
            first.append('qread1-review.json')
    return dict(status=status,owner='蓝区',next=side[model+'_next'],batch=side['batch'],
                deployment_scope='A2 '+('真实权重 TP2' if model=='q4' else '量化小样 TP2/EP2'),
                reviewed_source=r['review21']['source'],dual_entry=passed,
                first_errors=first,field_validation=False,qualification_granted=False)


def attach(rows,model):
    source=decisions()
    for r,side in zip(rows,source,strict=True):
        r['work']=reviewed_operational(r,side,model)
    results=Counter(r['work']['status'] for r in rows)
    return dict(review=INDEX.name,sha256=sha(INDEX.read_bytes()),counts=dict(results),
                documented=len(rows),qualification_granted=False)

def add_review(model):
    path=U/(model+'-41.json')
    data=read(path)
    summary=attach(data['rows'],model)
    data['work_review']=summary
    md=path.with_suffix('.md')
    title='## 蓝区工作范围与现场边界'
    lines=[md.read_text(encoding='utf8').partition(title)[0].rstrip(),'',title,'',
           '此表为 dev1505 范围快照。状态取自[逐项复核记录](impact22.tsv)。已验指本次蓝区部署下的双入口、消费和恢复，'
           '仍受该制品公共门槛约束。下列数字不授予现场资格。'
           '首错列指本次准入及适配的已关联首错，空项表示没有关联的新记录。历史专项保留在各行 JSON。','',
           '本表均由蓝区跟进。现场独有的事实和核查步骤见[分派复核](dispatch22.md)。'
           'A3 实机、完整 V4.1、实际大组、闭源算子及黄区 ELF 分开取证。','',
           '|行|批次|蓝区状态|开发写入 / 恢复|双入口变体数|首错|下一步或边界|',
           '|---:|---|---|---|---:|---|---|']
    for row in data['rows']:
        task=row['work']
        history=' / '.join('已证' if row[k] else '无独立证据'
                           for k in ('development_injection','development_recovery'))
        failures=' '.join('['+f.split('-')[0]+']('+f+')' for f in task['first_errors'])
        lines.append('|'+'|'.join([str(row['row']),task['batch'],task['status'],history,
                                  str(len(task['dual_entry'])),failures or '—',task['next']])+'|')
    md.write_bytes(('\n'.join(lines)+'\n').encode())
    path.write_bytes(pack(data))


def checked(model):
    doc=read(U/(model+'-41.json'))
    before=pack(doc)
    check(doc['work_review']==attach(doc['rows'],model) and pack(doc)==before,'WORK_REVIEW_DRIFT')
    return doc['work_review']
