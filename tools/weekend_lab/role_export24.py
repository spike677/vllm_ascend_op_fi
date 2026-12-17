"""Publish the reviewed criteria and the evidence for each deployment, without re-grading."""
import csv
from collections import defaultdict
from decimal import Decimal

from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from service_review20 import OUTPUT
from service_trial21 import ROLE_BUILDS

HEADER='## 当前判据和各批实测回执'
DECISIONS=('role-decisions24.tsv','alias-decisions29.tsv','cache-decisions39.tsv','mlp-decisions56.tsv','moe-decisions57.tsv','moe-replay65.tsv','tail-decisions63.tsv','gate-decisions69.tsv','vocabulary-decisions75.tsv','reduction-decisions.tsv','nonfinite-decisions.tsv','sampling-decisions.tsv','range-decisions.tsv','destination-decisions.tsv','key-mass-decisions.tsv')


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
    if recipe['role']=='sampler' and recipe['mode']=='repeat_counter':
        check(review['grade']!='原机理一致','CDF_NOT_EXPONENTIAL_DIVISION')
    if recipe['role']=='attention_key_mass':
        check(review['grade']!='原机理一致','KEY_MASS_LOGICAL_GROUP_ONLY')
        for route in [*proof['routes'].values(),proof['measurement']]:
            replay=route['key_mass']
            check(replay['verified'] and not replay['kernel_modified'] and
                  not replay['cache_written'],'KEY_MASS_READER_PROOF')
    if recipe['role']=='residual_destination':
        check(review['grade']!='原机理一致','DESTINATION_OPERAND_ONLY')
        for route in [*proof['routes'].values(),proof['measurement']]:
            evidence=route['destination']
            check(evidence['verified'] and not evidence['producer_pointer_changed'] and
                  not evidence['original_written'],'DESTINATION_READER_PROOF')
    if recipe['role']=='matmul_inputs':
        check(review['grade']!='原机理一致','UNOBSERVED_ACCUMULATOR')
        for route in [*proof['routes'].values(),proof['measurement']]:
            receipt=route['cancellation']
            check(receipt['verified'] and not receipt['accumulator_proven']
                  and not receipt['output_replaced'] and all(r['operand_reads']>0
                  for r in receipt['by_rank'].values()),'RANGE_OPERAND_PROOF')
    if recipe['role']=='projection_output':
        check(review['grade']=='效果代理','OUTPUT_PROXY_CLAIM')
    if recipe['role']=='head_reduction' and review['grade']=='原机理一致':
        for route in [*proof['routes'].values(),proof['measurement']]:
            result=route['reduction']['comparison']
            check(result['order_deltas']>0 and result['order_sensitive'],'ORDER_UNPROVEN')
            check(result['output_deltas']>0 and result['reverse_received']
                  and result['output_affected'],'ORDER_OUTPUT_UNPROVEN')
    return dict(**review,role=recipe['role'],site=recipe['scope'],adapter=recipe['adapter_version'],
                writes_and_consumption=True,routes=proof['routes'],
                measurement=proof['measurement'],comparison=proof.get('comparison'),
                **({'selection_control':proof['selection_control']} if recipe['role']=='expert_routing' else {}),
                historical_reproduction=False,
                field_validated=False,qualification_granted=False)


def reviewed_groups(model):
    groups=defaultdict(list)
    for review in (r for f in DECISIONS for r in table(f)):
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


def link_choices(matrix):
    snapshots={}
    for group in matrix['contract22']+matrix['roles24']:
        tag=group.get('window',group.get('formal'))
        filename=tag+'-choices.json'
        data=read(OUTPUT/filename)
        review=read(OUTPUT/(tag+'-review.json'))
        check(data['archive']==review['archive'] and data['wheel']==review['build']['sha256']
              and not data['measured'] and not data['qualification_granted'] and
              data['text_available']==('--skip-tokenizer-init' not in review['native_preflight']['launch']),
              'CHOICE_IDENTITY')
        coverage={}
        for z in data['records']:
            check(z['rows'] and z['mode'] not in coverage.setdefault(z['public'],{}),'CHOICE_DUPLICATE')
            coverage[z['public']][z['mode']]=z['rows']
        snapshots[tag]=(data['text_available'],coverage)
        matrix['criteria_source']['references'][filename]=sha((OUTPUT/filename).read_bytes())
    return snapshots


def effect(text_present,text_delta,token_delta):
    return dict(text_available=text_present,text_changed=text_delta if text_present else None,
                token_changed=token_delta)


def observed_routes(row,choices=None):
    """Only join routes contained in the same signed-off input, never across deployments."""
    result=[]
    for item in row['contract22']:
        if item['limited'] or not {'cfe','dcat'}<=set(item['routes']):
            continue
        check(item['consumer'] and item['recovered'] and not item['qualification_granted'],
              'PROJECTION_CLOSURE')
        result.append((item['window'],item['public'],item['deployment'],item['mechanism'],item['text_changed'],item['token_changed']))
    for item in row['roles24']:
        routes=item['routes']
        check({'cfe','dcat'}<=routes.keys() and item['writes_and_consumption'] and item['reader'] and
              not item['qualification_granted'] and all(p['audit'] and p['recovery']=='state_verified'
                  for p in routes.values()),'ROLE_CLOSURE')
        result.append((item['formal'],item['public'],item['deployment'],item['grade'],
                       any(p['text_change'] for p in routes.values()),
                       any(p['token_change'] for p in routes.values())))
    proofs=[]
    for w,p,d,g,t,k in result:
        available=None
        if choices is not None:
            available,inputs=choices[w]
            entries=inputs[p]
            answers=[a for route in entries.values() for a in route]
            check({'cfe','dcat'}<=entries.keys() and any(x['token_changed'] for x in answers)==k
                  and (not available or any(x['text_changed'] for x in answers)==t),'CHOICE_DELTA')
        proofs.append(dict(window=w,public=p,deployment=d,mechanism=g,**effect(available,t,k)))
    return proofs


def development(matrix,choices=None):
    """The model union and historical work snapshot answer different questions."""
    active=[]
    names=set()
    changed=[]
    tokens=[]
    unavailable=[]
    for row in matrix['rows']:
        proofs=observed_routes(row,choices)
        if proofs:
            active.append(row['row'])
        names.update((row['row'],r['public']) for r in proofs)
        if any(p['text_changed'] for p in proofs):
            changed.append(row['row'])
        if any(p['token_changed'] for p in proofs):
            tokens.append(row['row'])
        if proofs and not any(p['text_available'] for p in proofs):
            unavailable.append(row['row'])
        row['installed_closures']=proofs
    summary=dict(rows=active,variants=len(names),observed_changes=changed if active!=unavailable else None,
                 token_changes=tokens,text_unavailable=unavailable,
                 basis='same deployment dcat + CFE, real consumption, clean and audit',
                 scope='per-build observations',qualification_granted=False)
    matrix['installed_summary']=summary
    return summary


def full_target():
    """Link the installed parser observations, never infer a runtime binding."""
    from v41_roles45 import digest
    records={}
    for stack in ('v2','v3'):
        name=f'tp8-{stack}-dev32.json'
        observation=read(OUTPUT/name)
        roles=observation['parsed']['full']
        check(not any(roles[k] for k in ('actual_routing_proven','bound','device_used',
              'loaded_model','qualification_granted')) and not observation['roles']['bound']
              and not observation['devices_used'] and not observation['loaded_model']
              and not observation['qualified'] and roles['reference_match']
              and digest([roles['fields'],roles['owners'],roles['projected_roles']])==
              roles['role_sha256'],'FIELD_REFERENCE')
        records[stack]=dict(source=name,sha256=sha((OUTPUT/name).read_bytes()),
              image=observation['image'],wheel=observation['wheel'],
              reference=roles['metadata'],roles=roles['role_sha256'])
    check(all(records['v2'][k]==records['v3'][k] for k in ('reference','roles','wheel'))
          and records['v2']['image']!=records['v3']['image'],'FIELD_STACKS')
    group_file=OUTPUT/'cpu-dev32-full-index-group.json'
    group=read(group_file)
    fixture=group['full_index']
    trials={t['case']:t for t in group['tests']}
    normal=trials['normal']
    check(group['artifact']==records['v3']['wheel']==fixture['reference_wheel']
          and fixture['role_sha256']==records['v3']['roles']
          and fixture['metadata']==records['v3']['reference']
          and fixture['first']==roles['first_index_source']
          and fixture['candidates']==roles['owners']['query']
          and not group['devices_used'] and not group['qualification_granted']
          and not fixture['actual_routing_proven'] and not fixture['loaded_model']
          and normal['site']==f"language_model.model.layers.{fixture['first']}.self_attn.indexer.wq_b"
          and normal['restored'] and normal['distinct_processes']==normal['tp']==8
          and normal['consumed_per_rank']==2 and normal['trial_revoked_before_clean']
          and len(trials)==len(group['tests'])==15
          and all(trials[v]['exit']==4 for v in ('partial_heads','moved_owner','replica','reject'))
          and all(trials[v]['isolated'] and trials[v]['exit']==5
                  for v in ('missing','timeout','recovery','unknown')),'FIELD_INDEX_SIMULATION')
    return dict(hardware='A3',weights='full',tp=8,reference=dict(ep=8,dp=1,runner='V1'),
                index_control=dict(public='quant.scale_overestimate',mode='simulated',cases=len(trials),
                                   source=group_file.name,sha256=sha(group_file.read_bytes())),
                field_topology_observed=False,static_preflight=records,
                actual_routing_proven=False,qualification_granted=False,
                review='v41-tp8-review.md',review_sha256=sha((OUTPUT/'v41-tp8-review.md').read_bytes()))


def attach(model):
    path=OUTPUT/(model+'-41.json')
    matrix=read(path)
    check([r['row'] for r in matrix['rows']]==list(range(1,42)),'ORDER')
    reviewed=table('active-criteria24.tsv')
    rules={int(x['row']):dict(status=x['status'],condition=x['condition']) for x in reviewed}
    check(len(rules)==len(reviewed) and set(rules)<=set(range(1,42)),'RULES')
    groups=list(reviewed_groups(model))
    matrix['criteria_source']=dict(legacy='criteria and requirement are historical, work records dev1505, mechanism and review21 retain their original review scope',
            current='active_rule, installed_closures by deployment, contract22 and roles24 evidence, fixed_reference scores',
            references={name:sha((OUTPUT/name).read_bytes())
                        for name in ['active-criteria24.tsv',*DECISIONS]})
    matrix['roles24']=[g for g,_ in groups]
    for row in matrix['rows']:
        n=row['row']
        row['active_rule']=rules.get(n,dict(status='按逐项审查',condition=row['work']['next']))
        row['roles24']=[dict(r,deployment=g['deployment'],source=g['source']) for g,entries in groups
                        for r in entries if int(r['row'])==n]
        check(len({(r['public'],r['deployment']) for r in row['roles24']})==len(row['roles24']),'DUPLICATE')
    trace_tag={'q4':'qatt39','v41':'vatt41'}[model]
    trace=read(OUTPUT/(trace_tag+'-contrast.json'))
    check(trace['source']==trace_tag+'-review.json' and trace['model']==model and
          sha((OUTPUT/trace['source']).read_bytes())==trace['sha256'] and
          not any(trace[k] for k in ('trial','qualification_granted','actual_partition_proven',
                                     'reduction_order_proven')), 'UNARMED_SCOPE')
    for n in (33,35):
        matrix['rows'][n-1]['read_only_attention']=dict(
            model=model,archive=trace['archive'],wheel=trace['wheel'],image=trace['image'],
            record=trace_tag+'-contrast.json',review='attention-partitions.md',
            input_groups=len(trace['contrasts']),stable_equal=trace['stable_equal'],
            changed=trace['stable_equal_with_output_change'],trial=False,qualification_granted=False,
            remaining='actual kernel and S2 grouping' if n==33 else 'same-input first delta and actual reduction order')
    recent=development(matrix,link_choices(matrix))
    if model=='v41':
        matrix['field_target']=full_target()
        for r in matrix['rows']:
            r['field_scope']=dict(target='#/field_target',
                blue='A2 TP2/EP2 development only',
                blue_variants=sorted({c['public'] for c in r['installed_closures']}),
                runtime_binding_verified=False,field_validation=False)
    from score_report62 import publish
    scores_link=publish(model,matrix)
    md=path.with_suffix('.md')
    body=md.read_text(encoding='utf8').partition(HEADER)[0].partition('## 当前判据和归一化与位置回执')[0].rstrip()
    lines=[body,'',HEADER,'',scores_link,'',
           '[视觉只读复核](visual-discovery42.md)和[四镜像逐行核对](field-readiness43.json)单列候选与历史实测。第 20 行的投影回执只覆盖文本变体。视觉与[第 38 行](communication38.md)均未新增正式入口通过项。','',
           f"[第 33、35 行只读观测](attention-partitions.md)　[逐秩对照]({trace_tag}-contrast.json)中，"
           +f"{len(trace['contrasts'])} 组跨形状对照有 {trace['stable_equal']} 组重复稳定且操作数相同。"
           +("这些组未观察到输出差异。" if trace['stable_equal'] and not trace['stable_equal_with_output_change']
             else "未取得归约差异证据。")+"未开启故障，两行不计入双入口统计。",'',
           f"截至本次导出，按模型合并各部署已核实的安装后双入口记录，共 {len(recent['rows'])} 行、"
           f"{recent['variants']} 个公开变体。行号为 "+'、'.join(map(str,recent['rows']))+'。'
           '每个变体须在同一部署内完成 dcat 和 CFE、真实消费、恢复和审计。'
           'JSON 的 installed_closures 保留窗口和部署，work 仍指 dev1505。统一候选与现场验证另计。',
           '',f"同题末批按 choice index 对齐后，{len(recent['token_changes'])} 行观察到 token 变化。"+
           ('文本不可用，工作实例未初始化分词器。' if recent['observed_changes'] is None else
            f"可比文本中 {len(recent['observed_changes'])} 行回答变化。")+'完整 logits 另按实际采集范围记录。','',
           'JSON 中 criteria 和 requirement 保留历史描述，work 为 dev1505 快照，mechanism 与 review21 仅适用于原审查范围。当前按 active_rule、同部署 installed_closures 和对应变体契约核对。'
           '下表列出[判据修订](active-criteria24.tsv)。其余各行仍须查对应的逐项审查。','',
           '|库行|口径|当前核对条件|','|---:|---|---|']
    if model=='v41':
        lines[4:4]=['[完整权重目标与逐项取证](v41-tp8-review.md)适用于下表全部库行。目标为 A3 TP8。A2 TP2/EP2 小样只作开发回归，现场身份、真实分派与实机结果单列。','']
    for n,r in rules.items():
        lines.append(f"|{n}|{r['status']}|{r['condition']}|")
    if groups:
        lines.extend(['','[归一化与位置](role-decisions24.tsv)、[别名断开](alias-decisions29.tsv)、[主缓存](cache-decisions39.tsv)、[部分位置丢失](mlp-decisions56.tsv)、[专家与路由](moe-decisions57.tsv)和[回放边界修正](moe-replay65.tsv)按实际制品和读者核对。'
                      '注入期间的变化取正式入口末批相对基线的观察，存在独立的正常波动。'
                      '状态恢复包括全组清理、缓存处理、新请求和空闲审计。现场 ELF、A3 与统一候选均未认定。','',
                      '|行|部署与变体|dcat / CFE|机理|业务效果|清理后 token 差异次数|恢复|读者|',
                      '|---:|---|---|---|---|---:|---|---|'])
    for row in matrix['rows']:
        for r in row['roles24']:
            routes=list(r['routes'].values())
            effect='文本变化' if any(s['text_change'] for s in routes) else (
                'token 变化' if any(s['token_change'] for s in routes) else '未见变化')
            item=next(p for p in row['installed_closures'] if p['window']==r['formal'] and p['public']==r['public'])
            if not item['text_available']:
                effect='文本不可用，'+('token 变化' if item['token_changed'] else 'token 相同')
            lines.append(f"|{r['row']}|[{r['formal']} · {r['public']}]({r['source']})|通过 / 通过|"
                         f"{r['grade']}|{effect}|{sum(bool(s['off_change']) for s in routes)} / {len(routes)}|"
                         f"状态通过|{r['reader']}|")
    path.write_bytes(pack(matrix))
    md.write_bytes(('\n'.join(lines)+'\n').encode())
