"""Publish per-deployment score availability without changing any evidence gate."""
from collections import Counter
from q4_preflight19 import check,read,sha
from q4_compare19 import pack
from service_review20 import OUTPUT
from score_reference62 import STAGES,scores

# These projection captures predate role joins. Keep their distinct identities.
PROJECTION={'q4':('r5','qad7'),'v41':('vme7',)}


def extract(case):
    answers=case['choices']
    check(answers and [c['choice'] for c in answers]==list(range(len(answers))),'SCORE_CHOICES')
    kept=[]
    gaps=Counter()
    for c in answers:
        positions=c['positions']
        check(c['mask']==[int(p['valid']) for p in positions] and
              all(p['position']==i for i,p in enumerate(positions)),'SCORE_MASK')
        kept.extend(p for p in positions if p['valid'])
        gaps.update(p['reason'] for p in positions if not p['valid'])
    check(case['requested']==len(kept)+sum(gaps.values()) and case['effective']==len(kept) and
          case['samples']==len(answers) and
          scores([[v['logprob'][i] for v in kept] for i in range(3)])==case['score'],'SCORE_TOTALS')
    def changes(k):
        return None if any(c[k] is None for c in answers) else sum(c[k] for c in answers)
    return dict(**{k:case[k] for k in ('public','semantic','row','trace','health','score',
                                       'samples','scored_samples','requested','effective')},
                methods=dict(Counter(p['method'] for p in kept)), gaps=dict(gaps),
                **{k:changes(k) for k in ('text_changed','tokens_changed',
                                          'restored_text_changed','restored_tokens_changed')})


def evidence(tag,model,group):
    name=tag+'-scores.json'
    doc=read(OUTPUT/name)
    original=read(OUTPUT/(tag+'-review.json'))
    check(doc['tag']==tag and doc['model']==model and not doc['qualification_granted']
          and doc['wheel']==original['build']['sha256'] and doc['archive']==original['archive']
          and doc['image']==original['device']['image'] and doc['profiles']==original['profiles']
          and doc['measured']==original.get('listener',{}).get('measure',bool(doc['trace_index'][0])),'EFFECT_IDENTITY')
    audited={(r['row'],r['public'],r['semantic']) for r in original['validated'] if r['mode']=='dcat'}
    check(len(doc['results'])==len(audited) and audited==
          {(r['row'],r['public'],r['semantic']) for r in doc['results']},'SCORE_VARIANTS')
    if group:
        check(doc['archive']==group['measurement_archive'] and doc['wheel']==group['artifact']
              and doc['measured'],'SCORE_JOIN')
    ref=dict(source=name,sha256=sha((OUTPUT/name).read_bytes()),
             review_sha256=sha((OUTPUT/(tag+'-review.json')).read_bytes()),
             formal=group['formal'] if group else None,
             **{k:doc[k] for k in ('tag','archive','wheel','installation','image','measured',
                                   'environment_sha256','deployment_sha256','profiles')})
    return ref,[dict(tag=tag,**extract(case)) for case in doc['results']]


def fmt(v):
    return '—' if v is None else f'{v:.6f}'


def format_line(c):
    def vector(k):
        return ' / '.join(fmt(c['score'][stage][k]) for stage in STAGES) if c['score'] else '—'
    def change(kind):
        return '不可读' if c[kind] is None else str(c[kind])
    delta=c['score']['fault'] if c['score'] else {}
    issue='、'.join(f'{r}×{n}' for r,n in c['gaps'].items()) or '齐'
    health=c['health']
    numeric='无完整分数'
    if any(x['invalid_or_clamped'] or x['nonfinite_logits'] for x in health):
        numeric='异常，详见原件'
    elif all(x['candidates'] and x['nonfinite_logits']==0 for x in health):
        numeric='向量有限'
    elif all(x['selected_scores'] for x in health):
        numeric='所选分数有限'
    return (f"|{c['row']}|{c['public']} {c['semantic']}|[{c['tag']}]({c['tag']}-scores.json)|"
            f"{c['scored_samples']}/{c['samples']}|{c['effective']}/{c['requested']}|"
            f"{vector('nll')}|{vector('ppl')}|{fmt(delta.get('delta_nll'))}|{fmt(delta.get('ppl_ratio'))}|"
            f"{change('text_changed')} / {change('tokens_changed')}|{numeric}|{issue}|")


def attach_scores(model,matrix):
    windows=dict.fromkeys(PROJECTION[model])
    for group in matrix['roles24']:
        check(group['measured'] not in windows,'DUPLICATE_CAPTURE')
        windows[group['measured']]=group
    refs={}
    results=[]
    for tag,group in windows.items():
        ref,cases=evidence(tag,model,group)
        refs[tag]=ref
        results.extend(cases)
        matrix['criteria_source']['references'][ref['source']]=ref['sha256']
    results.sort(key=lambda c:(c['row'],c['public'],c['tag']))
    for row in matrix['rows']:
        row['fixed_reference']=[r for r in results if r['row']==row['row']]
    check(sum(len(r['fixed_reference']) for r in matrix['rows'])==len(results),'UNMAPPED_SCORES')
    matrix['score_captures']=refs
    return results,refs

def publish(model,matrix):
    rows,refs=attach_scores(model,matrix)
    base=model+'-effect62'
    independent=[x for x in rows if refs[x['tag']]['measured']]
    total=sum(r['effective'] for r in independent)
    wanted=sum(r['requested'] for r in independent)
    scope='Qwen4 A2 TP2 真实权重' if model=='q4' else 'DeepSeek V4.1 A2 TP2 EP2 四层量化小样'
    notes=['# '+scope+'固定参考评分','',
           f'独立测量有 {total}/{wanted} 个生成位置可比。每个窗口按自身基线取参考答案，跨版本结果分列。'
           '这些数值描述样本变化，机理、状态恢复和正式资格分别复核。','',
           '三阶段依次为基线、故障和清理后。每个样本按输入 token、choice index、位置和完整前缀对齐，'
           '三阶段共用有效位置。NLL 按有效 token 数加权，PPL 为 exp(NLL)。'
           'ΔNLL 和 PPL 比值比较故障和基线，清理后的差值与比值见逐项 JSON。'
           '回答与 token 列计自由生成变化的样本数。','',
           '完整向量由两个 rank 对照，离线按 FP64 归一化。API 只复用实际返回的同一 token 分数。'
           '不同 token 的首位置仅在参考分数已证实时保留，之后的不同前缀全部排除。'
           '缺分、无效分、非有限值均不填零。短生成的部分评分只描述共同可比区间。','']
    columns=['|行|公开名及版本|原件|样本|位置|NLL 三阶段|PPL 三阶段|ΔNLL|PPL 比值|回答 / token|数值检查|未计位置|',
             '|---:|---|---|---:|---:|---|---|---:|---:|---|---|---|']
    if model=='q4':
        notes+=['r5 是 dev1501 的独立测量。qad7 是 dev1507 双入口验收中的 dcat 请求，单列作补充。'
                '二者的 wheel 和输入不同。','']
    else:
        notes+=['小样关闭了分词器初始化。文本不可读时仅记录 token，真实权重的语义效果待现场测量。','']
    gaps=[]
    for enabled,title in [(True,'独立测量'),(False,'正式入口中的可比位置')]:
        subset=[r for r in rows if refs[r['tag']]['measured']==enabled]
        if not subset:
            continue
        notes+=['## '+title,'',*columns,*map(format_line,subset),'']
        for r in subset:
            if r['effective']<r['requested'] or not enabled:
                gaps.append(dict(tag=r['tag'],row=r['row'],public=r['public'],semantic=r['semantic'],
                                 reason=r['gaps'] if enabled else dict(no_independent_capture=True)))
    notes+=['## 补测范围','',
            '以下缺口只涉及效果。相同语义、制品与部署可复用已有证据。'
            '需要完整参考长度时，在独立测量中固定基线前缀逐位取分。','']
    for tag in refs:
        group=[r for r in gaps if r['tag']==tag]
        if not group:
            continue
        why='补独立采集' if not refs[tag]['measured'] else (
            '补参考 token 分数' if all(not x['effective'] for x in rows if x['tag']==tag) else
            '仅补缺失的参考位置')
        notes+=['- '+tag+' '+why+'。'+'、'.join(x['public'] for x in group)+'。']
    notes+=['',f'[制品、部署、原件摘要与分项结果]({base}.json)']
    doc=dict(model=model,captures=refs,details=rows,gaps=gaps,scorable=total,requested=wanted,
             qualification_granted=False)
    (OUTPUT/(base+'.md')).write_bytes(('\n'.join(notes)+'\n').encode())
    (OUTPUT/(base+'.json')).write_bytes(pack(doc))
    matrix['criteria_source']['references'][base+'.json']=sha(pack(doc))
    return f'[固定参考序列的 NLL 和 PPL]({base}.md)逐项列出基线、故障、清理后及未计入的位置。'
