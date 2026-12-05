"""Compact r4 output; consumes saved values and explicit presentation context."""
import math


def render(action, v, *, name=None, seconds=None, marker=None, context=None):
    from . import display_support as p
    context=context or {};s=p.body(v)
    if not isinstance(s,dict):s=v
    name=name or context.get('mechanism') or v.get('mechanism') or s.get('mechanism') or '当前部署'
    lines=[];time_text=f' · {seconds:.1f} 秒' if seconds is not None and action in ('inject','clean') else ''
    def line(text):lines.append(p.spaced(text))
    def head(status, label=name):line(f'[{status}] {label}{time_text}')
    def detail():
        if marker:lines.append(('JSON_FILE=' if context.get('output_mode')=='script' else '详情：')+marker)
    def location():
        target=v if action=='show' else context.get('target_record',{})
        t=p.targets(target)
        if t['total'] is None:return
        groups=list(t['groups'])
        modules='、'.join(groups[:2])+(' 等' if len(groups)>2 else '')
        if not modules:modules='、'.join(t['outside'])
        line('位置：'+p.clip(f'{len(t["layers"])} 层 · {modules} · {t["total"]:,} 个目标',90))
    def warning():
        def unverified(value):
            if isinstance(value,dict):return value.get('environment_status')=='UNVERIFIED_ENVIRONMENT' or any(unverified(x) for x in value.values())
            if isinstance(value,list):return any(unverified(x) for x in value)
            return False
        env=unverified(v) or context.get('environment_status')=='UNVERIFIED_ENVIRONMENT'
        if action=='show':
            reg=v.get('registration') or {}
            env=env or not (reg.get('qualification_granted') is True and reg.get('implementation_status')=='FORMAL_PASS')
        if env:line('警告：未验证环境')
    if action=='progress':
        # Existing logs may name internal checks. Only retain operation/wait events.
        for raw in v['lines']:
            if raw.startswith(('开启中，已等待 ','清除中，已等待 ')):line(raw)
        return '\n'.join(lines)+'\n'
    if v.get('exit_code',0) and 'sessions' not in v:
        head('无法开启' if action=='inject' else '操作失败')
        why,fix=p.ERRORS.get(str(v.get('error')),('操作未完成','查看详情并检查服务'))
        safe=v.get('state_unchanged') is True and v.get('service_healthy') is True
        if str(v.get('error','')).startswith('DEPLOYMENT_CONTROL_REFUSED:'):why='Worker 拒绝本次控制操作'
        state='未改动状态，服务可继续' if safe else '已发生改动，恢复未证实' if v.get('state_unchanged') is False else '改动状态未知'
        if v.get('scheduler_paused') or v.get('pause_uncertain'):
            line('原因：'+why+'；服务已暂停' if v.get('scheduler_paused') else '原因：'+why+'；调度状态未确认，服务已隔离')
            line('处理：'+('执行 dcat "clean '+name+'"，确认恢复后继续服务' if v.get('recovery_action')=='clean' else '停止接入此实例，保存详情并重启服务'))
        else:
            line(f'原因：{why}；{state}')
            line('处理：'+('' if safe else '暂停新流量；')+fix)
    elif action=='show':
        w=p.WORDS.get(name)
        head('可用' if v.get('applicability')=='AVAILABLE' else '不适用',(w[0]+' — '+name) if w else name)
        if w:line('作用：'+w[1])
        location();warning()
    elif action=='inject':
        head('已开启' if s.get('enabled') is True else '状态未知')
        location();warning()
        line('下一步：发起推理，再运行 dcat "query '+name+'"')
    elif action in ('query','clean') and 'sessions' not in v:
        known,total=p.total_state(s)
        bad=bool(s.get('anomalous_ranks') or s.get('first_failure') or not known or s.get('recovery_required') or (known and total.get('failed',0)>0))
        if action=='clean':
            proof=s.get('recovery') or {};ranks=v.get('audit',{}).get('ranks',[])
            zero=len(ranks)==2 and {r.get('rank') for r in ranks}=={0,1} and all(r.get(k)==0 for r in ranks for k in ('leases','owners','bindings','wrappers'))
            restored=all(proof.get(k) is True for k in ('restored','bytes_restored','canary_exact','resources_zero')) and zero and not s.get('recovery_required')
            head('已关闭' if restored else '恢复未证实')
            line('已恢复，可以继续服务' if restored else '恢复未证实；暂停新流量，查看详情')
            if not restored:
                for r in s.get('ranks',[]):
                    if r.get('state')!='KNOWN' or r.get('counters',{}).get('failed',0):line(f'rank {r.get("rank")}：'+('状态未知' if r.get('state')!='KNOWN' else p.counters(r.get('counters',{}))))
        else:
            head('状态未知' if bad else '运行中' if s.get('enabled') else '已关闭')
            elapsed=context.get('enabled_elapsed_seconds')
            if s.get('enabled') and type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0 and context.get('elapsed_basis')=='SAME_ENABLE_CYCLE_MONOTONIC':
                line(f'已开启 {int(elapsed)//60} 分 {int(elapsed)%60} 秒')
            business=v.get('presentation',{}).get('request_counts',{}).get('business')
            chunks=[]
            if type(business) is int:chunks.append(f'已注入 {business:,} 个请求')
            # No source-joined calls in current originals: never use all-origin totals.
            joined=context.get('business_counts') or {}
            if known and not bad and joined.get('complete') is True and joined.get('request_count')==business and joined.get('basis')=='ALL_BUSINESS_REQUESTS_ALL_RANKS':
                if type(joined.get('applied')) is int:chunks.append(f'算子调用 {joined["applied"]:,} 次')
                if type(joined.get('failed')) is int:chunks.append(f'失败 {joined["failed"]:,}')
            elif known and not bad and total.get('failed')==0:chunks.append('失败 0')
            if chunks:line(' · '.join(chunks))
            if bad:
                line('原因：运行证据异常，改动状态待确认')
                line('处理：暂停新流量，查看详情')
                for r in s.get('ranks',[]):
                    if r.get('state')!='KNOWN' or r.get('counters',{}).get('failed',0):line(f'rank {r.get("rank")}：'+('状态未知' if r.get('state')!='KNOWN' else p.counters(r.get('counters',{}))))
            snap=s.get('persistent_snapshot') or {};limit=snap.get('limit_bytes')
            near=type(limit) is int and limit>0 and any(type(r.get('bytes')) is int and r['bytes']>=limit*.7 for r in snap.get('ranks',[]))
            if snap.get('warning') or snap.get('exceeded') or near:line('警告：证据快照接近或超过上限，请先 clean')
        warning()
    elif action=='report':
        res=v.get('result',v);m=res.get('summary',{});line('效果报告 '+m.get('mechanism',name))
        a,b,pa,pb,nf=p.report_values(res.get('record',{}),m)
        def cell(x):return p.decimal(x) if type(x) in (int,float) else '—'
        line('指标             基线             故障             变化')
        for label,x,y,z in [('NLL',a,b,cell(m.get('delta_nll_mean'))),('PPL',pa,pb,'× '+cell(m.get('ppl_ratio'))),('非有限值',nf,m.get('nonfinite_count'),cell(m['nonfinite_count']-nf) if type(nf) is int and type(m.get('nonfinite_count')) is int else '—')]:
            line(label+' '*(17-p.width(label))+cell(x).ljust(17)+cell(y).ljust(17)+z)
        if type(m.get('text_changed')) is bool:line('原 4 题回答：'+('有变化' if m['text_changed'] else '无变化'))
        # report is a measurement table, not a five-line named control operation.
    elif action=='list':
        head('可用','当前部署能力')
        for group in v.get('groups',{}).values():
            for r in group:
                line(('可用  ' if r.get('applicability')=='AVAILABLE' else '不适用  ')+r['mechanism'])
        warning()
    elif 'sessions' in v:
        head('状态未知' if any(r.get('state')=='UNKNOWN' for r in v['sessions']) else '运行中' if any(r.get('state')=='ACTIVE' for r in v['sessions']) else '已关闭','全会话')
        for r in v['sessions']:
            if r.get('state') in ('ACTIVE','UNKNOWN'):line(r['mechanism']+'：'+('运行中' if r['state']=='ACTIVE' else '状态未知'))
    elif action=='startup':
        head('可用','服务就绪');line('下一步：dcat "list fault"')
    else:raise ValueError(action)
    detail()
    return '\n'.join(lines)+'\n'
