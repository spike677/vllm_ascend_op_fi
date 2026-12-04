"""Offline design mockups only: no product imports, RPC, service, or injection.

Run from repository root. All source records stay immutable. This preview is not
the approved production renderer; sample approval precedes product integration.
"""
import collections
import copy
import hashlib
import json
import math
import re
import statistics
import tarfile
import unicodedata
from pathlib import Path
from description_data import WORDS, INTERNAL_KINDS

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R3 = ROOT / 'releases/blue-q38-a2-v1-p5-b1-20261204-r3'
R2 = ROOT / 'releases/blue-q38-a2-v1-p5-b1-20261204-r2'

def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(value, encoding='utf8', newline='\n')
def store(p, value): write(p, json.dumps(value, ensure_ascii=False, indent=2)+'\n')
def width(s): return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
def clip(s, n):
    s = spaced(re.sub(r'[\x00-\x1f\x7f]', ' ', str(s)))
    if width(s) <= n: return s
    out = ''
    for c in s:
        if width(out+c) > n-3: break
        out += c
    return out+'...'
def spaced(s):
    s=re.sub(r'([\u4e00-\u9fff])([A-Za-z0-9])',r'\1 \2',str(s))
    return re.sub(r'([A-Za-z0-9])([\u4e00-\u9fff])',r'\1 \2',s)
def field(k, v):
    k=spaced(k)
    return ('  '+k+'：'+' '*max(0,16-width(k)) if k else ' '*20)+spaced(v)
def number(v): return f'{v:,}' if type(v) is int else '未提供'
def decimal(v): return f'{v:,.6g}' if type(v) in (int,float) else ''
def body(v): return v.get('result') or v.get('recovery') or v
def counters(c): return '施加 '+number(c.get('applied'))+'；改变 '+number(c.get('changed'))+'；失败 '+number(c.get('failed'))
def public_coverage(name, rows):
    return [dict(x) for x in rows if name != '28.fia.query_partition_proxy' or x['row'] == 35]

def coverage(v): return '、'.join(str(x['row']) for x in public_coverage(v.get('mechanism'), v.get('coverage',[]))) or '未提供'

ERRORS = {
 'PRODUCT_ATTACHMENT_CONTRACT_REJECTED': ('当前配置不满足注入条件', '检查部署、许可和目标配置'),
 'SERVICE_INDEX_FILE_MISSING': ('找不到故障控制服务', '启动对应 profile 的服务后重试'),
 'PROVIDER_UNAVAILABLE': ('注入能力未获准启用', '检查验收许可或正式登记'),
 'PRODUCT_PROFILE_UNKNOWN': ('部署配置不存在', '选择已配置的 profile'),
 'OWNER_MISMATCH': ('当前会话由其他 owner 持有', '由原 owner 完成关闭和恢复'),
 'PRODUCT_AUTOMATIC_WRAPPER_OWNER_CHANGED': ('包装所属会话已改变', '保留审计原件并恢复原会话'),
}

def report_values(record, summary):
    pairs=[];baseline=[]
    for worker in record.get('workers',[]):
        for phase in worker.get('phases',[]):
            for row in phase.get('logits',[]):
                stat=row.get('statistics',{})
                if phase.get('phase')=='baseline':
                    nf=row.get('nonfinite')
                    if isinstance(nf,dict) and all(type(nf.get(k)) is int for k in ('nan','posinf','neginf')):
                        baseline.append(sum(nf[k] for k in ('nan','posinf','neginf')))
                if (phase.get('phase')=='fault_tf' and phase.get('teacher_forcing') is True
                    and row.get('position',0)>0 and stat.get('same_prefix') is True
                    and all(type(stat.get(k)) in (int,float) and math.isfinite(stat[k]) for k in ('base_nll','fault_nll'))):
                    pairs.append((stat['base_nll'],stat['fault_nll']))
    a=b=pa=pb=None
    if pairs and len(pairs)==summary.get('forced_decode_positions') and summary.get('nll_reason') is None:
        delta=statistics.mean(y-x for x,y in pairs)
        if math.isclose(delta,summary.get('delta_nll_mean',math.inf),rel_tol=1e-12,abs_tol=1e-12):
            a,b=(statistics.mean(p[i] for p in pairs) for i in (0,1))
            try:pa,pb=math.exp(a),math.exp(b)
            except OverflowError:pa=pb=None
    return a,b,pa,pb,sum(baseline) if baseline else None

def targets(v):
    raw=v.get('resolved_targets')
    if not isinstance(raw,list):return dict(total=None,layers=[],groups={},outside=[],raw_count=None)
    layers=set();groups=collections.Counter();outside=[]
    for name in sorted(set(raw)):
        m=re.search(r'(?:^|\.)layers\.(\d+)\.(.+)',name)
        if m:layers.add(int(m[1]));groups[m[2]]+=1
        else:outside.append(name)
    return dict(total=len(set(raw)),layers=sorted(layers),groups=dict(sorted(groups.items(),key=lambda x:(-x[1],x[0]))),outside=outside,raw_count=len(raw))

def layer_span(ns):
    if not ns:return '未提供'
    if len(ns)==1:return str(ns[0])
    steps={b-a for a,b in zip(ns,ns[1:])}
    if len(steps)==1:
        step=steps.pop();return f'{ns[0]}–{ns[-1]}'+(f'，间隔 {step}' if step!=1 else '')
    return '、'.join(map(str,ns))

def range_text(r):
    if not r:return ''
    return '；'.join(t for k,t in [('max_context','上下文 '+number(r.get('max_context'))),('max_tokens','生成 '+number(r.get('max_tokens'))+' token'),('max_num_seqs',number(r.get('max_num_seqs'))+' 序列')] if k in r)

def total_state(s):
    rows=s.get('ranks',[]);cs=s.get('counts',{});total=cs.get('known_rank_total',{})
    complete=cs.get('complete') is True and bool(rows) and all(r.get('state')=='KNOWN' and all(type(r.get('counters',{}).get(k)) is int for k in ('applied','changed','failed')) for r in rows)
    match=complete and all(sum(r['counters'][k] for r in rows)==total.get(k) for k in ('applied','changed','failed'))
    return match,total

def reason_text(s):
    failure=s.get('first_failure')
    if isinstance(failure,dict):return str(failure.get('code') or failure.get('error') or failure.get('reason') or '首个失败详情见原件')
    if failure:return str(failure)
    anomalies=s.get('anomalous_ranks') or []
    codes=sorted({str(code) for r in anomalies if isinstance(r,dict) for code in r.get('reasons',[])})
    return ' / '.join(codes) if codes else 'rank计数或合计缺失/不一致'

def render(action, v, *, name=None, seconds=None, marker=None, context=None):
    """Pure draft: only explicitly supplied records; no enrichment from live state."""
    context=context or {};s=body(v);name=name or v.get('mechanism') or s.get('mechanism') or '当前部署'
    if action=='progress':
        stage_map={
            '阶段：Worker RPC:demoncat_capabilities:':'检查可用能力',
            '阶段：Worker RPC:demoncat_deployment_control:select':'选择已登记配置',
            '阶段：金丝雀校验请求':'执行金丝雀校验请求',
            '阶段：Worker RPC:demoncat_fault_rpc:prepare':'准备本次注入',
            '阶段：Worker RPC:demoncat_fault_rpc:enable':'开启故障',
            '阶段：Worker RPC:demoncat_fault_rpc:disable':'关闭与恢复校验',
            '阶段：Worker RPC:demoncat_fault_rpc:unregister':'解除绑定',
        }
        result=[];last=None
        for line in v['lines']:
            if re.fullmatch(r'(开启中|清除中)，已等待 \d+ 秒',line):result.append('[进行中] '+line)
            elif line in stage_map and stage_map[line]!=last:
                last=stage_map[line];result.append('[阶段] '+last)
        return '\n'.join(result)+'\n'
    time_text=f'  {seconds:.1f} 秒' if seconds is not None else ''
    lines=[]
    def head(status,obj=name):lines.append(f'[{"FAIL" if status in ("被拒绝","恢复未证实") else "UNKNOWN" if status=="状态未知" else "OK"}] {status}  {obj}{time_text}')
    def f(k,value):
        if value and ('未提供' not in str(value) or k=='元素级统计'):lines.append(field(k,value))
    next_command=f'dcat "query {name}"'
    if v.get('exit_code',0):
        head('被拒绝' if v['exit_code']==4 else '状态未知')
        code=str(v.get('error','UNKNOWN_ERROR'))
        explanation,action_text=ERRORS.get(code,('操作未完成','查看原件并检查服务状态'))
        f('原因',explanation)
        safe=v.get('state_unchanged') is True and v.get('service_healthy') is True
        f('影响','未改动状态，服务可继续' if safe else '状态未知，暂停新流量')
        f('错误码',code)
        f('处理',action_text)
        next_command='dcat "query fault"'
    elif 'sessions' in v:
        unknown=[r for r in v['sessions'] if r.get('state')=='UNKNOWN']
        head('状态未知' if unknown else '可用','全会话')
        for r in unknown:f('状态未知',r['mechanism']+' / '+str(r.get('reason','原因未提供')))
        for r in v['sessions']:
            if r.get('state')=='ACTIVE':f('已开启',r['mechanism']+' / owner '+clip(r.get('owner'),12)+'；代际 '+str(r.get('generation','未提供')))
        if not unknown and not any(r.get('state')=='ACTIVE' for r in v['sessions']):f('活动会话','无（索引内会话均已确认关闭）')
        next_command='dcat "list fault"'
    elif action=='list':
        head('可用','当前部署能力')
        f('部署',str(v.get('session',{}).get('session_name','未提供')))
        rows=[r for group in v.get('groups',{}).values() for r in group]
        n=sum(r.get('applicability')=='AVAILABLE' for r in rows)
        f('概览',f'{v.get("deployment_profile","未提供")} / 可用 {n} / 受限 {len(rows)-n}')
        lines.append('  状态    机制                                         库行')
        for r in rows:lines.append('  '+('可用  ' if r.get('applicability')=='AVAILABLE' else '不可用')+'  '+r['mechanism'].ljust(43)+'  '+coverage(r))
        next_command='dcat "show <机制名>"'
    elif action=='show':
        reg=v.get('registration') or {};w=WORDS.get(name)
        title=w[0] if w else name
        kind=w[2] if w else '覆盖待确认'
        heading=f'{spaced(title)} — {name}（故障库第 {coverage(v)} 行 · {kind}）'
        # Wrap at the qualifier boundary; never truncate the machine name.
        head('可用' if v.get('applicability')=='AVAILABLE' else '不可用',heading)
        if width(lines[-1])>100:
            lines[-1]=lines[-1].split('（故障库第',1)[0].rstrip()+time_text
            f('覆盖',f'故障库第 {coverage(v)} 行 · {kind}')
        desc=(w[1] if w else str(v.get('semantic_role','说明未提供')))
        verified=reg.get('qualification_granted') is True and reg.get('implementation_status')=='FORMAL_PASS'
        qualification='正式登记' if reg.get('mode')=='PRODUCT_REGISTERED' and verified else '验收' if reg.get('mode') in ('PRODUCT_ACCEPTANCE_ONLY','PRODUCT_ACCEPTANCE') else '未登记'
        f('环境',('已验证' if verified else '未验证环境')+' · '+qualification)
        f('作用',clip(desc,80))
        t=targets(v);ns=t['layers'];gs=list(t['groups'].items());gtext=' · '.join(k+' '+str(n) for k,n in gs[:5])
        if len(gs)>5:gtext+=' · 其他 '+str(sum(n for k,n in gs[5:]))
        target_text=f'{number(t["total"])} 个；{len(ns)} 层（{layer_span(ns)}）' if t['total'] is not None else ''
        outside=' · '.join(t['outside'])
        folded=bool(outside) and width(spaced(target_text+'；层外 '+outside))<=80
        f('登记目标',target_text+('；层外 '+outside if folded else ''))
        # Each group and its number remains intact. Fold into up to two rows.
        chunks=[];current=''
        for group in gtext.split(' · '):
            if current and width(current+' · '+group)>80:chunks.append(current);current=group
            else:current=(current+' · '+group).strip(' · ')
        if current:chunks.append(current)
        for j,chunk in enumerate(chunks[:2]):f('模块' if j==0 else '',chunk)
        if outside and not folded:f('非层目标',clip(outside,80))
        deployment=reg.get('deployment_identity','')
        parts=deployment.split(' / ')
        if len(parts)==5:
            hardware,version,cann,profile,tp=parts
            hardware=hardware.replace('Ascend','Ascend ')
            version='.'.join(version.split('+')[0].split('.')[:2])
            deployment=f'{hardware} · vLLM-Ascend {version} · CANN {cann}'
            deployment+=' · '+context['model_label'] if context.get('model_label') else ''
            deployment+=' · '+tp
        f('部署',deployment)
        f('已验证范围',range_text(reg.get('validated_range')))
        f('服务容量',range_text(reg.get('range')))
        f('效果展示',context.get('display') or ('数值偏差，不产生 NaN/Inf' if name=='39.matmul_range' else 'NLL/PPL 与回答对比'))
        next_command=f'dcat "inject {name}"'
    elif action=='inject':
        head('已开启' if s.get('enabled') is True else '状态未知')
        f('会话','owner '+clip(s.get('owner','未提供'),24)+'；代际 '+str(v.get('presentation',{}).get('generation','未提供')))
        f('请求','等待符合条件的推理请求')
        canary=v.get('presentation',{}).get('request_counts',{}).get('canary')
        if type(canary) is int:f('金丝雀基线',f'{canary:,} 次')
    elif action in ('query','clean'):
        known,total=total_state(s);proof=s.get('recovery') or {};ar=v.get('audit',{}).get('ranks',[])
        zero=len(ar)==2 and {r.get('rank') for r in ar}=={0,1} and all(r.get(k)==0 for r in ar for k in ('leases','owners','bindings','wrappers'))
        restored=all(proof.get(k) is True for k in ('restored','bytes_restored','canary_exact','resources_zero')) and zero and not s.get('recovery_required')
        bad=s.get('anomalous_ranks') or s.get('first_failure') or not known
        head(('已关闭' if restored else '恢复未证实') if action=='clean' else ('状态未知' if bad else '已开启' if s.get('enabled') else '已关闭'))
        if action=='clean':
            f('恢复','字节 '+('已恢复' if proof.get('bytes_restored') else '未证实')+'；金丝雀 '+('一致' if proof.get('canary_exact') else '未证实'))
            f('审计','rank 0、rank 1 资源为 0' if restored else '恢复证明不完整；暂停新流量，保留审计原件')
        else:
            f('原因' if bad else '会话',reason_text(s) if bad else 'owner '+clip(s.get('owner','未提供'),24)+'；代际 '+str(v.get('presentation',{}).get('generation','未提供')))
            c=v.get('presentation',{}).get('request_counts')
            f('请求来源',f'业务 {number(c.get("business"))}；测量 {number(c.get("measurement"))}；金丝雀 {number(c.get("canary"))}' if c else '')
        for r in s.get('ranks',[]):f('rank '+str(r.get('rank'))+' 调用',counters(r.get('counters',{})) if r.get('state')=='KNOWN' else '状态未知')
        f('合计调用',counters(total) if known else '状态未知')
        if action=='query':
            recent=(s.get('recent_requests') or [{}])[-1]
            f('最近请求',str(recent['request_id'])+'；施加 '+number(recent.get('coverage',{}).get('applied'))+' 次' if recent.get('request_id') else '#'+str(recent['request_number']) if 'request_number' in recent else '')
            snap=s.get('persistent_snapshot') or {}
            for r in snap.get('ranks',[]):
                b=r.get('bytes');limit=snap.get('limit_bytes')
                text=f'rank {r["rank"]}：{b/1048576:.2f} MiB / {limit/1048576:g} MiB（{100*b/limit:.2f}%）' if type(b) is int and type(limit) is int and limit>0 else ''
                f('警告快照' if snap.get('warning') or snap.get('exceeded') else '快照',text+('；先 clean' if snap.get('warning') or snap.get('exceeded') else ''))
            f('元素级统计','本版未提供')
        next_command='可继续服务' if action=='clean' and restored else f'dcat "clean {name}"' if action=='query' and not bad else f'dcat "query {name}"'
    elif action=='report':
        res=v.get('result',v);m=res.get('summary',{});head('效果报告',m.get('mechanism',name))
        a,b,pa,pb,nf=report_values(res.get('record',{}),m)
        def cell(x):return decimal(x) if type(x) in (int,float) else '—'
        lines.append('  指标                 基线             故障             变化')
        for label,x,y,z in [('NLL',a,b,cell(m.get('delta_nll_mean'))),('PPL',pa,pb,'× '+cell(m.get('ppl_ratio'))),('非有限值',nf,m.get('nonfinite_count'),cell(m['nonfinite_count']-nf) if type(nf) is int and type(m.get('nonfinite_count')) is int else '—')]:
            lines.append('  '+spaced(label)+' '*(21-width(spaced(label)))+cell(x).ljust(17)+cell(y).ljust(17)+z)
        questions=res.get('record',{}).get('questions',{})
        items=questions.get('questions') if isinstance(questions,dict) else questions
        f('测量题数',str(len(items))+' 题' if isinstance(items,list) else '')
        if isinstance(items,list) and type(m.get('text_changed')) is bool:f(f'原 {len(items)} 题测量回答','有变化' if m['text_changed'] else '无变化')
        next_command=None
    elif action=='startup':
        head('可用','服务就绪（历史原件）');f('API',context.get('api_ready','未提供'));f('故障控制',context.get('control_ready','未提供'))
        f('profile',context.get('profile','未提供'))
        caps=v.get('capabilities',{});ranks=sorted({c['rank'] for rs in caps.values() for c in rs if 'rank' in c});f('已响应rank','、'.join(map(str,ranks)) or '未提供')
        f('可用机制',str(len(caps))+' 个（各机制rank原件见详情）')
        f('日志',clip(context.get('log','未提供'),80));next_command='dcat "list fault"'
    else:raise ValueError(action)
    if next_command:f('下一步',next_command)
    if marker:lines.append('JSON_FILE='+marker)
    return '\n'.join(lines)+'\n'

def decode_embedded(path):
    raw=Path(path).read_text(encoding='utf8');decoder=json.JSONDecoder();values=[]
    while raw:
        i=raw.find('{')
        if i<0:break
        try:v,n=decoder.raw_decode(raw[i:])
        except ValueError:raw=raw[i+1:];continue
        values.append(v);raw=raw[i+n:]
    return values[-1]

def main():
    entries=[];facts=[]
    from coverage_revision import main as revise_coverage
    revise_coverage()
    errors=['# 常见错误说明','','|错误码|原因|处理|','|---|---|---|']
    errors += ['|'+code+'|'+message+'|'+action+'|' for code,(message,action) in ERRORS.items()]
    errors += ['','影响按本次证据显示：无写入且服务健康时为“未改动状态，服务可继续”；其余为“状态未知，暂停新流量”。']
    write(OUT/'error-codes.md','\n'.join(errors)+'\n')
    metadata=read(ROOT/'dcatpfi_tools/metadata.json')['mechanisms'];meta={m['mechanism']:m for m in metadata}
    names=[r['mechanism'] for r in read(ROOT/'docs/worker_core_v1/q38_a2_full_20261201/environment-applicability-49.json')['rows']]
    assert len(names)==49 and set(names)==set(WORDS),(len(names),set(names)^set(WORDS))
    typical={r['row']:r for r in read(OUT/'corrected-demo/typical-rows.json')['rows']}
    descriptions=[]
    for name in names:
        title,description,kind,limits=WORDS[name];m=meta[name];cov=public_coverage(name,m['coverage']);row=cov[0]['row'];demo=typical.get(row,{})
        descriptions.append(dict(mechanism=name,title=title,description=description,location=m['semantic_role'],coverage=cov,kind=kind,limits=limits,
            internal_kind=INTERNAL_KINDS[name],display='数值偏差，不产生 NaN/Inf' if name=='39.matmul_range' else demo.get('display','NLL/PPL 与回答对比'),display_basis='库行典型方案',
            original={k:m[k] for k in ('semantic_role','transform','fidelity','coverage')},source_pointer='/mechanisms/'+str(metadata.index(m)),source_sha256=sha(ROOT/'dcatpfi_tools/metadata.json')))
    store(OUT/'descriptions.json',dict(status='REVIEW_DRAFT_NOT_PRODUCT_METADATA',rows=descriptions))
    store(OUT/'classification-counts.json',dict(collections.Counter(d['kind'] for d in descriptions)))
    md=['# 49 项覆盖性质归类（待确认）','','对外采用三类：原机理复现、机理模拟、现象代理。详细位置、适用边界和证据索引见 descriptions.json。第 28 行分母重复贡献未实现；query32 代理归第 35 行。','','|机制|库行|名称与作用|覆盖性质|效果展示|','|---|---|---|---|---|']
    for d in descriptions:md.append('|'+ '|'.join([d['mechanism'],'、'.join(str(x['row']) for x in d['coverage']),spaced(d['title']+'：'+d['description']),d['kind'],d['display']])+'|')
    write(OUT/'descriptions.md','\n'.join(md)+'\n')
    def sample(label,action,v,source,*,name=None,seconds=None,marker=None,context=None,kind='REAL_ORIGINAL',join=None):
        if not marker and action!='progress':
            record=OUT/'records'/(label+'.json');store(record,v);marker=str(record.resolve())
        before=json.dumps(v,sort_keys=True);text=render(action,v,name=name,seconds=seconds,marker=marker,context=context)
        assert before==json.dumps(v,sort_keys=True),'SOURCE_MUTATED'
        path=OUT/'samples'/(label+'.txt');write(path,text)
        if kind.startswith('SYNTHETIC') or kind=='REAL_ORIGINAL_FIELDS_ONLY':
            fp=OUT/'fixtures'/(label+'.json');store(fp,v);source=dict(source,fixture_path=fp.relative_to(OUT).as_posix(),fixture_sha256=sha(fp))
        entries.append(dict(sample=path.relative_to(OUT).as_posix(),action=action,kind=kind,source=source,join=join,render_args=dict(name=name,seconds=seconds,marker=marker,context=context),output_sha256=sha(path),line_count=len(text.splitlines()),
            max_body_columns=max(width(x) for x in text.splitlines() if not x.startswith('JSON_FILE=')),machine_path_columns=max([width(x) for x in text.splitlines() if x.startswith('JSON_FILE=')]+[0])))
    def ref(p):return dict(path=Path(p).relative_to(ROOT).as_posix(),sha256=sha(p))
    l3path=ROOT/'releases/blue-q38-a2-v1-p5-b-20261203/yellow-review/l3.json'
    record=next(r for r in read(l3path)['records'] if r['mechanism']=='external.mlp_output_rows')
    mlp=dict(mechanism=record['mechanism'],applicability=record['applicability'],registration=record,
             coverage=meta[record['mechanism']]['coverage'],resolved_targets=record['resolved_targets'])
    sample('row7-mlp-show','show',mlp,dict(**ref(l3path),pointer='/records/mechanism=external.mlp_output_rows'),
           name=record['mechanism'],kind='REAL_ORIGINAL_FIELDS_ONLY',context={'model_label':'Qwen3.8-27B W8A8'})
    for d in sorted((R3/'evidence/window1').glob('row-*')):
        run=read(d/'run.json');name=run['mechanism'];row=30 if name in ('18.variance_under4','18.variance_over4') else run['row']
        for action in ['show','inject','query','clean','measurement-report']:
            v=read(d/(action+'.json'));timing=next((x['seconds'] for x in run['commands'] if x['label']==action),None)
            marker=next((x[10:] for x in (d/(action+'.stdout')).read_text(encoding='utf8').splitlines() if x.startswith('JSON_FILE=')),None)
            if action=='measurement-report':
                args=next(x['args'] for x in run['commands'] if x['label']==action)
                marker=args[args.index('--output')+1]
            sample(f'r3-row{row}-{action}','report' if action=='measurement-report' else action,v,ref(d/(action+'.json')),name=name,seconds=timing,marker=marker,join=ref(d/'run.json'),context={'model_label':'Qwen3.8-27B W8A8','model_label_source':'负责人确认的本组合名称（2026-12-04补充）'} if action=='show' else None)
        show=read(d/'show.json');query=read(d/'query.json');clean=read(d/'clean.json')
        facts.append(dict(row=row,original_artifact_row=run['row'],mechanism=name,targets=targets(show),ranks=query['result']['ranks'],total=query['result']['counts'],recent=query['result']['recent_requests'][-1],query_snapshot=query['result'].get('persistent_snapshot'),clean_snapshot=clean['recovery'].get('persistent_snapshot'),source=[ref(d/(n+'.json')) for n in ('show','query','clean')]))
    archive=R3/'evidence/window1/final-originals.tar.gz'
    with tarfile.open(archive) as t:
        listing=json.load(t.extractfile('reader-list.json'));ready=json.load(t.extractfile('service/ready.json'))
    sample('r3-list','list',listing,dict(**ref(archive),member='reader-list.json'),marker=next(x[10:] for x in (R3/'evidence/window1/duplicate-cfe-list.stdout').read_text(encoding='utf8').splitlines() if x.startswith('JSON_FILE=')))
    logs=(R3/'evidence/window1/host.log').read_text(encoding='utf8')
    ready_marker=logs.split('完整就绪原件：')[-1].strip()
    sample('r3-startup','startup',ready,dict(**ref(archive),member='service/ready.json'),marker=ready_marker,context=dict(api_ready='已就绪（host.log）',control_ready='已就绪（host.log）',profile=listing['deployment_profile'],log=logs.split('日志：')[-1].split('；')[0]),join=ref(R3/'evidence/window1/host.log'))
    d=R3/'evidence/window1/row-14-external_row14_int8_token_post';name='external.row14_int8_token_post'
    for verb in ('inject','clean'):
        sample('r3-'+verb+'-stderr','progress',dict(lines=(d/(verb+'.stderr')).read_text(encoding='utf8').splitlines()),ref(d/(verb+'.stderr')),kind='REAL_PROGRESS_LOG')
    controls=[('missing-rank','query',read(d/'query.json'),'删除rank1 counters并标UNKNOWN'),('recovery-unproven','clean',read(d/'clean.json'),'将字节恢复证明改为缺失'),('snapshot-warning','query',read(d/'query.json'),'把rank0快照设为上限75%，warning为是')]
    controls[0][2]['result']['ranks'][1]={'rank':1,'state':'UNKNOWN'};controls[0][2]['result']['counts']['complete']=False
    controls[1][2]['recovery']['recovery'].pop('bytes_restored')
    snap=controls[2][2]['result']['persistent_snapshot'];snap['ranks'][0]['bytes']=snap['limit_bytes']*3//4;snap['warning']=True
    for label,action,v,mutation in controls:
        sample('fixture-'+label,action,v,ref(d/('clean.json' if action=='clean' else 'query.json')),name=name,kind='SYNTHETIC_LAYOUT_ONLY: '+mutation)
    refusal=dict(exit_code=4,error='PRODUCT_ATTACHMENT_CONTRACT_REJECTED')
    sample('fixture-refused','inject',refusal,{'fixture':'exit4 layout only; not live evidence'},name=name,kind='SYNTHETIC_LAYOUT_ONLY')
    sample('fixture-refused-no-write','inject',dict(refusal,state_unchanged=True,service_healthy=True),
           {'fixture':'explicit no-write and health proof layout only'},name=name,kind='SYNTHETIC_LAYOUT_ONLY')
    missing=read(ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r3-display-20261204/release-install-check.json')['missing_service_negatives'][0]
    sample('real-service-missing','list',dict(exit_code=missing['exit_code'],error=missing['stdout'].splitlines()[0].split('：',1)[1]),{'path':'docs/worker_core_v1/q38_a2_full_20261201/b1-r3-display-20261204/release-install-check.json','pointer':'/missing_service_negatives/0'},name='当前部署',kind='REAL_ORIGINAL_FIELDS_ONLY')
    r2cases=0
    for d in sorted((R2/'evidence').glob('*/row-*')):
        if not (d/'run.json').is_file():continue
        run=read(d/'run.json');r2cases+=1
        for action in ['show','inject','query','clean']:
            v=decode_embedded(d/(action+'.stdout'));join=None
            if action=='clean':v=dict(v,audit=read(d/'audit.json'));join=ref(d/'audit.json')
            sample(f'r2-{d.parent.name}-{d.name}-{action}',action,v,ref(d/(action+'.stdout')),name=run['mechanism'],kind='REAL_R2_ORIGINAL_REPLAY',join=join)
    assert r2cases==16
    store(OUT/'facts.json',facts);store(OUT/'sample-index.json',dict(status='PREVIEW_AWAIT_OWNER_APPROVAL',r2_cases=r2cases,samples=entries))
    violations=[dict(sample=e['sample'],lines=e['line_count'],columns=e['max_body_columns']) for e in entries if e['max_body_columns']>100 or e['action'] not in ('list','startup','progress') and e['line_count']>12]
    store(OUT/'layout-check.json',dict(status='PASSED' if not violations else 'REVIEW_REQUIRED',samples=len(entries),r2_cases=r2cases,violations=violations,long_machine_paths=[e['sample'] for e in entries if e['machine_path_columns']>100],production_files_changed=False))
    preview=['# r4 回显样张（待确认）','','[49 项三类归类](descriptions.md) · [映射勘误与统计](coverage-review.md) · [第 7 行手动命令](corrected-demo/manual/row7.md) · [来源与 SHA](sample-index.json) · [回显规范](../cli-output-style.md)','','本轮使用短句说明作用与状态；效果报告显示基线、故障和变化，SHA 留在 JSON。第 7 行主变体改为 MLP 行置零，原投影增益记录作为第二变体保留。','','样张来源：既有登记与运行原件。拒绝和缺证场景为标明来源的离线夹具；第 7 行 MLP 当前展示登记信息，新的演示效果尚待实跑。','','## 样张']
    for e in entries:
        if e['kind']=='REAL_R2_ORIGINAL_REPLAY':continue
        preview+=['',f'### {e["sample"]} — {e["kind"]}','','```text',(OUT/e['sample']).read_text(encoding='utf8').rstrip(),'```']
    preview+=['','## 实施顺序','','确认归类和样张后接入 r4，再运行 CPU 与 A2 验证。']
    write(OUT/'README.md','\n'.join(preview)+'\n')
    print(json.dumps(dict(samples=len(entries),r2_cases=r2cases,descriptions=len(descriptions),violations=violations),ensure_ascii=False))

if __name__=='__main__':main()
