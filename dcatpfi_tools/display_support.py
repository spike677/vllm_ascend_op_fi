"""Pure display calculations; no RPC or state mutation."""

import collections, math, re, statistics, unicodedata

from .display_descriptions import WORDS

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

def number(v): return f'{v:,}' if type(v) is int else '未提供'

def decimal(v): return f'{v:,.6g}' if type(v) in (int,float) else ''

def body(v): return v.get('result') or v.get('recovery') or v

def counters(c): return '施加 '+number(c.get('applied'))+'；改变 '+number(c.get('changed'))+'；失败 '+number(c.get('failed'))

ERRORS = {
 'dcat: command template mismatch': ('没有这个故障名称', '运行 dcat "list fault" 核对名称'),
 'dcat: unsupported parameter': ('命令包含不支持的参数', '按 show 的命令格式重试'),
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

def total_state(s):
    rows=s.get('ranks',[]);cs=s.get('counts',{});total=cs.get('known_rank_total',{})
    complete=cs.get('complete') is True and bool(rows) and all(r.get('state')=='KNOWN' and all(type(r.get('counters',{}).get(k)) is int and r['counters'][k]>=0 for k in ('applied','changed','failed')) for r in rows)
    match=complete and all(sum(r['counters'][k] for r in rows)==total.get(k) for k in ('applied','changed','failed'))
    return match,total
